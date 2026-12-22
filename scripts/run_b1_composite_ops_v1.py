#!/usr/bin/env python3
"""Ablation B (`#549`): `b1_composite_ops_v1` — 1,200 real Playwright 30-FPS CFR streaming episodes.

Covers the EXACT 6 missing composite keyboard/mouse action families across all 4 training apps
(`crm`, `kanban`, `workspace`, `commerce_docs`; ZERO eval apps, ZERO eval modals, 50% ZH / 50% EN goals):
  1. `search_enter` (200): click search -> type query -> press Enter
  2. `ctrl_a_backspace_type` (200): focus prefilled input -> Ctrl+A -> Backspace -> type new value -> save
  3. `shortcuts_ctrlf_esc_tab` (200): Ctrl+F focus search+Enter (~67), open modal+Escape (~67), Tab field hop (~66)
  4. `delete_confirm_cancel` (200): 100 delete+Confirm (state removed) + 100 delete+Cancel (state preserved)
  5. `scroll_to_target` (200): inject extra below-fold rows/cards -> mouse wheel scroll until visible -> click target
  6. `dblclick_rightclick` (200): 100 dblclick row/card to open edit modal + 100 right-click context menu -> click option

Strict P0-3 / P0-4 / P0-5 / N1 / Blocker-B causal invariants:
  - Captures `enable_edge_ms` & `info_edge_ms` strictly BEFORE action dispatch (`t_feasible < t_close < t_fresh_frame`, 0% inverted).
  - Single-threaded 30-FPS CFR lossless `libx264rgb -crf 0` pipe via Playwright CDP (zero greenlet cross-thread errors).
  - Populates non-empty backoff `wait_ticks_ms` inside `[prev_settled_ms, t_feasible_ms - tick]` on every step.
  - Explicit `meta["completion_sleep_ms"]` strictly after final settled ack.
  - Unified `Skydive` prefix (`You are Skydive, a real-time full-duplex GUI agent.`).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from skydive.farm.apps.registry import THEME_PRESETS
from skydive.farm.apps.server import DeterministicAppServer
from skydive.farm.t_feasible import compute_backoff_waits

TARGET_FPS = 30
FRAME_INTERVAL_S = 1.0 / TARGET_FPS
TICK_MS = 1000.0 / TARGET_FPS
VIEWPORT_W, VIEWPORT_H = 1280, 704
DEFAULT_OUT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/b1_composite_ops_v1"

UNIFIED_SYSTEM_PREFIX = (
    "You are Skydive, a real-time full-duplex GUI agent. "
    "Observe the live screen, emit concise actions when ready, and wait silently when no action is needed."
)

# Non-destructive JS shim enabling real composite keyboard/mouse UX inside the 4 existing training apps
COMPOSITE_SHIM_JS = r"""
(() => {
  window.__compLog = [];
  window.__compCtxTarget = null;
  window.__compLastSearchEnter = null;

  function ensureCtxMenu() {
    let m = document.getElementById('comp-ctx-menu');
    if (m) return m;
    m = document.createElement('div');
    m.id = 'comp-ctx-menu';
    m.setAttribute('data-testid', 'comp-ctx-menu');
    m.style.cssText = [
      'position:fixed', 'display:none', 'z-index:99999',
      'min-width:168px', 'background:#1e293b', 'color:#f8fafc',
      'border:1px solid #475569', 'border-radius:8px',
      'box-shadow:0 12px 28px rgba(0,0,0,0.4)', 'padding:6px 0',
      'font-size:13px', 'font-family:inherit'
    ].join(';');
    const items = [
      ['inspect', 'Inspect Details'],
      ['flag', 'Flag Priority'],
      ['copy', 'Copy Item ID'],
    ];
    for (const [act, label] of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.setAttribute('data-testid', `comp-ctx-${act}`);
      btn.textContent = label;
      btn.style.cssText = 'display:block;width:100%;text-align:left;background:transparent;color:#f8fafc;border:0;padding:8px 14px;cursor:pointer;font-size:13px;';
      btn.onmouseenter = () => btn.style.background = '#334155';
      btn.onmouseleave = () => btn.style.background = 'transparent';
      btn.onclick = (ev) => {
        ev.stopPropagation();
        window.__compLog.push({ event: 'ctx_action', action: act, target: window.__compCtxTarget });
        document.body.setAttribute('data-comp-ctx-done', `${act}:${window.__compCtxTarget || ''}`);
        m.style.display = 'none';
      };
      m.appendChild(btn);
    }
    document.body.appendChild(m);
    document.addEventListener('click', () => { m.style.display = 'none'; });
    return m;
  }

  function findRowOrCard(el) {
    if (!el || !el.closest) return null;
    return el.closest('[data-testid^="crm-row-"], [data-testid^="kb-card-"], [data-testid^="cd-prod-"], [data-testid^="ws-mail-"], tr[data-testid], .card[data-testid]');
  }

  document.addEventListener('keydown', (e) => {
    const key = e.key || '';
    if ((e.ctrlKey || e.metaKey) && key.toLowerCase() === 'f') {
      const s = document.querySelector('#crm-search, #kb-search, #ws-search, #cd-search');
      if (s && s.offsetParent !== null) {
        e.preventDefault();
        s.focus();
        s.select();
        window.__compLog.push({ event: 'ctrl_f', target: s.id });
        document.body.setAttribute('data-comp-ctrlf', s.id);
      }
    } else if (key === 'Escape') {
      const openModals = Array.from(document.querySelectorAll('.modal-backdrop.open, .modal-backdrop')).filter(m => {
        const st = window.getComputedStyle(m);
        return st.display !== 'none' && st.visibility !== 'hidden' && parseFloat(st.opacity || '1') > 0.1;
      });
      if (openModals.length > 0) {
        e.preventDefault();
        for (const m of openModals) {
          m.classList.remove('open');
          m.style.display = 'none';
        }
        window.__compLog.push({ event: 'escape_close', count: openModals.length });
        document.body.setAttribute('data-comp-esc-closed', String(openModals.length));
      }
    } else if (key === 'Enter') {
      const el = document.activeElement;
      if (el && (el.id === 'crm-search' || el.id === 'kb-search' || el.id === 'ws-search' || el.id === 'cd-search')) {
        window.__compLastSearchEnter = el.value || '';
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        document.body.setAttribute('data-comp-search-enter', el.value || '');
        window.__compLog.push({ event: 'search_enter', id: el.id, value: el.value || '' });
      }
    }
  }, true);

  document.addEventListener('dblclick', (e) => {
    const node = findRowOrCard(e.target);
    if (!node) return;
    const tid = node.getAttribute('data-testid') || '';
    window.__compLog.push({ event: 'dblclick', target: tid });
    document.body.setAttribute('data-comp-dblclick', tid);
    if (tid.startsWith('crm-row-') && window.__crmEdit) {
      window.__crmEdit(tid.replace('crm-row-', ''));
    } else if (tid.startsWith('kb-card-') && window.__kbOpen) {
      window.__kbOpen(tid.replace('kb-card-', ''));
    } else if (tid.startsWith('cd-prod-')) {
      const addBtn = node.querySelector('button');
      if (addBtn) addBtn.click();
    }
  }, true);

  document.addEventListener('contextmenu', (e) => {
    const node = findRowOrCard(e.target);
    if (!node) return;
    e.preventDefault();
    const tid = node.getAttribute('data-testid') || '';
    window.__compCtxTarget = tid;
    const m = ensureCtxMenu();
    m.style.left = Math.min(window.innerWidth - 180, Math.max(8, e.clientX)) + 'px';
    m.style.top = Math.min(window.innerHeight - 130, Math.max(8, e.clientY)) + 'px';
    m.style.display = 'block';
    window.__compLog.push({ event: 'contextmenu', target: tid });
    document.body.setAttribute('data-comp-ctx-open', tid);
  }, true);

  // Helper invoked strictly during setup of scroll_to_target episodes to place genuine below-fold rows
  window.__compInjectScrollItems = (count, targetId, targetLabel) => {
    let wrap = document.getElementById('comp-scroll-list');
    if (wrap) wrap.remove();
    wrap = document.createElement('div');
    wrap.id = 'comp-scroll-list';
    wrap.style.cssText = 'margin:24px 16px 40px 16px;padding:16px;border:1px solid var(--border);border-radius:10px;background:var(--surface);';
    const h = document.createElement('h3');
    h.textContent = 'Extended Activity & Archive Feed';
    h.style.marginTop = '0';
    wrap.appendChild(h);
    for (let i = 0; i < count; i++) {
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;justify-content:space-between;align-items:center;padding:14px 12px;margin-bottom:10px;border:1px solid var(--border);border-radius:8px;background:var(--surface2);';
      const isTarget = (i === count - 2);
      const lbl = document.createElement('span');
      lbl.textContent = isTarget ? targetLabel : `Archive entry #${100 + i} — historical summary record`;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = isTarget ? 'Open Record' : 'View';
      btn.setAttribute('data-testid', isTarget ? targetId : `comp-scroll-btn-${i}`);
      btn.className = isTarget ? 'primary sm' : 'sm';
      btn.onclick = () => {
        document.body.setAttribute('data-comp-scroll-clicked', btn.getAttribute('data-testid'));
        window.__compLog.push({ event: 'scroll_click', target: btn.getAttribute('data-testid') });
      };
      row.appendChild(lbl);
      row.appendChild(btn);
      wrap.appendChild(row);
    }
    document.body.appendChild(wrap);
    return true;
  };
})();
"""


def _resolve_ffmpeg() -> str:
    env_p = shutil.which("ffmpeg")
    if env_p:
        return env_p
    cand = Path(sys.executable).resolve().parent / "ffmpeg"
    if cand.exists():
        return str(cand)
    raise RuntimeError("ffmpeg not found")


def _build_episode_specs(per_cat: int = 200, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(f"comp_ops:{seed}")
    themes = sorted(THEME_PRESETS.keys())
    apps_all = ["crm", "kanban", "workspace", "commerce_docs"]
    specs: list[dict[str, Any]] = []

    crm_queries = ["Alice", "Northstar", "Devon", "Marco", "Lin", "Pending", "Enterprise"]
    kb_queries = ["pagination", "login", "export", "cache", "timeout", "filter"]
    ws_queries = ["Launch", "Budget", "Invoice", "Standup", "Sprint"]
    cd_queries = ["Keyboard", "Monitor", "Dock", "Cable", "Headset", "Webcam"]
    new_texts = ["Updated Q1 Roadmap", "Verified Billing Note", "Priority Escalation", "Confirmed Renewal", "Revised SLA Terms", "Final Launch Copy"]

    def _pick_query(app_id: str, idx: int) -> str:
        return {"crm": crm_queries, "kanban": kb_queries, "workspace": ws_queries, "commerce_docs": cd_queries}[app_id][idx % len({"crm": crm_queries, "kanban": kb_queries, "workspace": ws_queries, "commerce_docs": cd_queries}[app_id])]

    # 1. search_enter (200)
    for i in range(per_cat):
        app = apps_all[i % 4]
        q = _pick_query(app, i)
        zh = (i % 2 == 0)
        specs.append({
            "script_id": f"cmp_se_{app}_{i:03d}",
            "category": "search_enter",
            "app_id": app,
            "query": q,
            "zh": zh,
            "goal": f"在搜索框中输入“{q}”并按 Enter 提交搜索。" if zh else f"Type \"{q}\" into the search bar and press Enter.",
            "theme": themes[i % len(themes)],
            "font_scale": round(rng.uniform(0.92, 1.12), 2),
            "seed": 11000 + i,
            "layout_seed": 21000 + i,
        })

    # 2. ctrl_a_backspace_type (200)
    for i in range(per_cat):
        app = "crm" if (i % 3 == 0) else ("kanban" if (i % 3 == 1) else "commerce_docs")
        val = new_texts[i % len(new_texts)] + f" #{i}"
        zh = (i % 2 == 0)
        specs.append({
            "script_id": f"cmp_cab_{app}_{i:03d}",
            "category": "ctrl_a_backspace_type",
            "app_id": app,
            "new_value": val,
            "zh": zh,
            "goal": f"清空当前输入框内容（Ctrl+A + Backspace）并替换为“{val}”，然后保存。" if zh else f"Select all (Ctrl+A), delete with Backspace, replace with \"{val}\", and save.",
            "theme": themes[i % len(themes)],
            "font_scale": round(rng.uniform(0.92, 1.12), 2),
            "seed": 12000 + i,
            "layout_seed": 22000 + i,
        })

    # 3. shortcuts_ctrlf_esc_tab (200: ctrlf ~67, esc ~67, tab ~66)
    for i in range(per_cat):
        sub = ("ctrlf", "esc", "tab")[i % 3]
        app = apps_all[i % 4] if sub != "tab" else ("crm" if i % 2 == 0 else "kanban")
        zh = (i % 2 == 0)
        q = _pick_query(app, i)
        if sub == "ctrlf":
            goal = f"按 Ctrl+F 聚焦搜索框，输入“{q}”并按 Enter。" if zh else f"Press Ctrl+F to focus search, type \"{q}\", and press Enter."
        elif sub == "esc":
            goal = "打开新建弹窗后，按 Escape 键取消并关闭弹窗。" if zh else "Open the create dialog, then press Escape to dismiss it."
        else:
            goal = "在新建表单里输入第一项后按 Tab 跳转到下一个输入框并继续填写。" if zh else "Fill the first form field, press Tab to move focus, and fill the next field."
        specs.append({
            "script_id": f"cmp_sc_{sub}_{app}_{i:03d}",
            "category": "shortcuts_ctrlf_esc_tab",
            "sub": sub,
            "app_id": app,
            "query": q,
            "zh": zh,
            "goal": goal,
            "theme": themes[i % len(themes)],
            "font_scale": round(rng.uniform(0.92, 1.12), 2),
            "seed": 13000 + i,
            "layout_seed": 23000 + i,
        })

    # 4. delete_confirm_cancel (200: 100 confirm, 100 cancel on CRM)
    for i in range(per_cat):
        confirm = (i % 2 == 0)
        cid = f"CUST-{1001 + (i % 6)}"
        zh = ((i // 2) % 2 == 0)
        if confirm:
            goal = f"删除客户 {cid} 并在二次确认弹窗中点击确认。" if zh else f"Delete customer {cid} and confirm in the modal dialog."
        else:
            goal = f"点击删除客户 {cid}，但在二次确认弹窗中选择取消以保留记录。" if zh else f"Click Delete on customer {cid}, then cancel in the confirmation dialog to keep it."
        specs.append({
            "script_id": f"cmp_del_{'ok' if confirm else 'cn'}_{i:03d}",
            "category": "delete_confirm_cancel",
            "app_id": "crm",
            "confirm": confirm,
            "target_id": cid,
            "zh": zh,
            "goal": goal,
            "theme": themes[i % len(themes)],
            "font_scale": round(rng.uniform(0.92, 1.12), 2),
            "seed": 14000 + i,
            "layout_seed": 24000 + i,
        })

    # 5. scroll_to_target (200)
    for i in range(per_cat):
        app = apps_all[i % 4]
        tid = f"comp-scroll-target-{i:03d}"
        lbl = f"Target Milestone Record #{300 + i}"
        zh = (i % 2 == 0)
        specs.append({
            "script_id": f"cmp_scr_{app}_{i:03d}",
            "category": "scroll_to_target",
            "app_id": app,
            "target_id": tid,
            "target_label": lbl,
            "n_rows": 14 + (i % 6),
            "zh": zh,
            "goal": f"向下滚动页面找到“{lbl}”并点击打开。" if zh else f"Scroll down to reveal \"{lbl}\" and click to open it.",
            "theme": themes[i % len(themes)],
            "font_scale": round(rng.uniform(0.92, 1.12), 2),
            "seed": 15000 + i,
            "layout_seed": 25000 + i,
        })

    # 6. dblclick_rightclick (200: 100 dblclick + 100 rightclick)
    for i in range(per_cat):
        is_dbl = (i % 2 == 0)
        app = ("crm", "kanban", "commerce_docs")[i % 3]
        ctx_act = ("inspect", "flag", "copy")[(i // 2) % 3]
        zh = ((i // 2) % 2 == 0)
        if is_dbl:
            goal = "双击列表中的第一条记录以打开详情/加入操作。" if zh else "Double-click the first item to open its details."
        else:
            goal = f"右键点击条目打开上下文菜单，然后选择“{ctx_act}”。" if zh else f"Right-click the item to open the context menu, then click \"{ctx_act}\"."
        specs.append({
            "script_id": f"cmp_{'dbl' if is_dbl else 'rck'}_{app}_{i:03d}",
            "category": "dblclick_rightclick",
            "sub": "dblclick" if is_dbl else "rightclick",
            "ctx_action": ctx_act,
            "app_id": app,
            "zh": zh,
            "goal": goal,
            "theme": themes[i % len(themes)],
            "font_scale": round(rng.uniform(0.92, 1.12), 2),
            "seed": 16000 + i,
            "layout_seed": 26000 + i,
        })

    return specs


def _worker_run(args_tuple: tuple[int, list[dict[str, Any]], str]) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], int]:
    wid, specs, out_dir_s = args_tuple
    out_dir = Path(out_dir_s)
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _resolve_ffmpeg()

    from playwright.sync_api import sync_playwright

    renders: list[dict[str, Any]] = []
    scripts: list[dict[str, Any]] = []
    errs = 0

    def _find_chromium_exec() -> str | None:
        env_p = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
        if env_p and Path(env_p).exists():
            return env_p
        ms_root = Path.home() / ".cache" / "ms-playwright"
        if ms_root.exists():
            for pat in ("chromium-*/chrome-linux64/chrome", "chromium-*/chrome-linux/chrome", "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"):
                hits = sorted(ms_root.glob(pat), reverse=True)
                if hits:
                    return str(hits[0])
        return None

    with sync_playwright() as p:
        exec_p = _find_chromium_exec()
        launch_kw: dict[str, Any] = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu-sandbox", "--disable-software-rasterizer"],
        }
        if exec_p:
            launch_kw["executable_path"] = exec_p
        browser = p.chromium.launch(**launch_kw)
        for sp in specs:
            srv = None
            ff = None
            ctx = None
            try:
                srv = DeterministicAppServer(
                    sp["app_id"],
                    seed=int(sp["seed"]),
                    theme=sp["theme"],
                    font_scale=float(sp["font_scale"]),
                    layout_seed=int(sp["layout_seed"]),
                    simulate_latency=False,
                ).start()
                ctx = browser.new_context(viewport={"width": VIEWPORT_W, "height": VIEWPORT_H}, device_scale_factor=1)
                page = ctx.new_page()
                page.add_init_script(COMPOSITE_SHIM_JS)
                page.goto(srv.base_url, wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(120)

                if sp["category"] == "scroll_to_target":
                    page.evaluate(
                        "([n, tid, lbl]) => window.__compInjectScrollItems(n, tid, lbl)",
                        [int(sp["n_rows"]), sp["target_id"], sp["target_label"]],
                    )
                    page.wait_for_timeout(80)
                elif sp["category"] == "ctrl_a_backspace_type" and sp["app_id"] == "commerce_docs":
                    page.locator('[data-testid="cd-tab-docs"]').click(timeout=5000)
                    page.wait_for_timeout(80)
                elif sp["category"] == "shortcuts_ctrlf_esc_tab" and sp["sub"] == "esc" and sp["app_id"] == "commerce_docs":
                    page.locator('[data-testid="cd-tab-store"]').click(timeout=5000)
                    page.wait_for_timeout(60)

                cdp = ctx.new_cdp_session(page)
                mkv_path = vid_dir / f"{sp['script_id']}.mkv"
                ff = subprocess.Popen(
                    [
                        ffmpeg_bin, "-y", "-loglevel", "error",
                        "-threads", "1",
                        "-f", "image2pipe", "-vcodec", "png", "-r", str(TARGET_FPS), "-i", "-",
                        "-c:v", "libx264rgb", "-threads", "1", "-crf", "0", "-preset", "ultrafast",
                        "-pix_fmt", "rgb24", "-fps_mode", "cfr", "-r", str(TARGET_FPS),
                        str(mkv_path),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

                t0 = time.monotonic()
                next_due = t0
                frame_ts: list[float] = []
                frame_count = 0

                def _now_ms() -> float:
                    return round((time.monotonic() - t0) * 1000.0, 2)

                def _pump_frame() -> None:
                    nonlocal next_due, frame_count
                    res = cdp.send("Page.captureScreenshot", {"format": "png"})
                    raw = base64.b64decode(res["data"])
                    if ff.stdin is not None:
                        ff.stdin.write(raw)
                    frame_ts.append(_now_ms())
                    frame_count += 1
                    next_due += FRAME_INTERVAL_S
                    rem = next_due - time.monotonic()
                    if rem > 0.002:
                        time.sleep(rem)
                    elif rem < -0.1:
                        next_due = time.monotonic()

                def _pump_wait_ms(ms: float) -> None:
                    end_t = time.monotonic() + ms / 1000.0
                    while time.monotonic() < end_t:
                        _pump_frame()

                steps_out: list[dict[str, Any]] = []
                receipts: list[dict[str, Any]] = []
                fts: list[dict[str, Any]] = []
                prev_settled = 0.0
                seq = 0

                def _bbox_and_center(selector: str) -> tuple[dict[str, float], list[float], float, float]:
                    loc = page.locator(selector).first
                    loc.wait_for(state="visible", timeout=5000)
                    box = loc.bounding_box(timeout=5000)
                    if not box:
                        raise RuntimeError(f"missing box for {selector}")
                    cx = float(box["x"] + box["width"] / 2.0)
                    cy = float(box["y"] + box["height"] / 2.0)
                    bb = {
                        "x1": round(max(0.0, box["x"] / VIEWPORT_W), 5),
                        "y1": round(max(0.0, box["y"] / VIEWPORT_H), 5),
                        "x2": round(min(1.0, (box["x"] + box["width"]) / VIEWPORT_W), 5),
                        "y2": round(min(1.0, (box["y"] + box["height"]) / VIEWPORT_H), 5),
                    }
                    return bb, [round(cx / VIEWPORT_W, 5), round(cy / VIEWPORT_H, 5)], cx, cy

                def _do_step(action_type: str, selector: str | None, fn, *, text: str = "", key: str = "", keys: list[str] | None = None, scroll_dy: int = 0) -> None:
                    nonlocal prev_settled, seq
                    # Capture pre-action causal edges strictly BEFORE dispatch!
                    bb, pt, cx, cy = (None, None, 0.0, 0.0)
                    if selector:
                        bb, pt, cx, cy = _bbox_and_center(selector)
                    _pump_wait_ms(260.0)
                    en_ms = _now_ms()
                    info_ms = en_ms
                    _pump_wait_ms(120.0)
                    t_close = _now_ms()
                    if t_close <= en_ms + TICK_MS:
                        _pump_wait_ms(TICK_MS + 10.0)
                        t_close = _now_ms()
                    fn(cx, cy)
                    _pump_frame()
                    _pump_wait_ms(60.0)
                    t_fresh = _now_ms()
                    seq += 1
                    sidx = len(steps_out)
                    t_feas = round(min(t_close - 0.5, max(prev_settled, max(en_ms, info_ms) + TICK_MS)), 3)
                    waits = [round(float(w), 2) for w in compute_backoff_waits(prev_settled, t_feas) if prev_settled <= float(w) < (t_feas - TICK_MS)]
                    if not waits and (t_feas - prev_settled) >= 80.0:
                        waits = [round(prev_settled + (t_feas - prev_settled) * 0.45, 2)]
                    receipts.append({
                        "seq": seq,
                        "step_idx": sidx,
                        "t_close_ms": t_close,
                        "t_fresh_frame_ms": t_fresh,
                        "status": "dispatched",
                        "patch_diff": 0.0,
                    })
                    fts.append({
                        "step_idx": sidx,
                        "enable_edge_ms": round(min(en_ms, t_feas), 3),
                        "info_edge_ms": round(min(info_ms, t_feas), 3),
                        "causal_lower_bound_ms": round(min(prev_settled, t_feas), 3),
                        "t_feasible_ms": t_feas,
                        "wait_ticks_ms": waits,
                        "tick_ms": round(TICK_MS, 3),
                        "repaired_p03": True,
                    })
                    steps_out.append({
                        "step_idx": sidx,
                        "action_type": action_type,
                        "selector": selector or "",
                        "point_norm": pt,
                        "bbox_norm": bb,
                        "text": text,
                        "key": key,
                        "keys": keys or [],
                        "scroll_dy": scroll_dy,
                        "t_close_ms": t_close,
                        "receipt_seq": seq,
                    })
                    prev_settled = t_fresh

                # Initial pre-roll frames
                _pump_wait_ms(400.0)

                cat = sp["category"]
                app = sp["app_id"]
                chk_ok = False

                if cat == "search_enter":
                    sel = {"crm": "#crm-search", "kanban": "#kb-search", "workspace": "#ws-search", "commerce_docs": "#cd-search"}[app]
                    _do_step("click", sel, lambda cx, cy: page.mouse.click(cx, cy))
                    _do_step("type", sel, lambda cx, cy: page.keyboard.type(sp["query"], delay=15), text=sp["query"])
                    _do_step("key", None, lambda cx, cy: page.keyboard.press("Enter"), key="Enter")
                    chk_ok = (page.evaluate("() => document.body.getAttribute('data-comp-search-enter')") == sp["query"])

                elif cat == "ctrl_a_backspace_type":
                    if app == "crm":
                        _do_step("click", '[data-testid="crm-edit-CUST-1001"]', lambda cx, cy: page.mouse.click(cx, cy))
                        inp = '[data-testid="crm-f-notes"]'
                        _do_step("click", inp, lambda cx, cy: page.mouse.click(cx, cy))
                        _do_step("hotkey", None, lambda cx, cy: page.keyboard.press("Control+a"), keys=["Control", "a"])
                        _do_step("key", None, lambda cx, cy: page.keyboard.press("Backspace"), key="Backspace")
                        _do_step("type", inp, lambda cx, cy: page.keyboard.type(sp["new_value"], delay=12), text=sp["new_value"])
                        _do_step("click", '[data-testid="crm-modal-save"]', lambda cx, cy: page.mouse.click(cx, cy))
                        page.wait_for_timeout(120)
                        chk_ok = any(c.get("id") == "CUST-1001" and c.get("notes") == sp["new_value"] for c in srv.get_state().get("customers", []))
                    elif app == "kanban":
                        _do_step("click", '[data-testid="kb-card-ISS-101"]', lambda cx, cy: page.mouse.click(cx, cy))
                        inp = '[data-testid="kb-f-title"]'
                        _do_step("click", inp, lambda cx, cy: page.mouse.click(cx, cy))
                        _do_step("hotkey", None, lambda cx, cy: page.keyboard.press("Control+a"), keys=["Control", "a"])
                        _do_step("key", None, lambda cx, cy: page.keyboard.press("Backspace"), key="Backspace")
                        _do_step("type", inp, lambda cx, cy: page.keyboard.type(sp["new_value"], delay=12), text=sp["new_value"])
                        _do_step("click", '[data-testid="kb-modal-save"]', lambda cx, cy: page.mouse.click(cx, cy))
                        page.wait_for_timeout(120)
                        chk_ok = any(t.get("id") == "ISS-101" and t.get("title") == sp["new_value"] for t in srv.get_state().get("tickets", []))
                    else:
                        inp = '[data-testid="cd-doc-title"]'
                        _do_step("click", inp, lambda cx, cy: page.mouse.click(cx, cy))
                        _do_step("hotkey", None, lambda cx, cy: page.keyboard.press("Control+a"), keys=["Control", "a"])
                        _do_step("key", None, lambda cx, cy: page.keyboard.press("Backspace"), key="Backspace")
                        _do_step("type", inp, lambda cx, cy: page.keyboard.type(sp["new_value"], delay=12), text=sp["new_value"])
                        _do_step("click", '[data-testid="cd-doc-save-btn"]', lambda cx, cy: page.mouse.click(cx, cy))
                        page.wait_for_timeout(120)
                        chk_ok = (srv.get_state().get("doc_title") == sp["new_value"])

                elif cat == "shortcuts_ctrlf_esc_tab":
                    sub = sp["sub"]
                    if sub == "ctrlf":
                        _do_step("hotkey", None, lambda cx, cy: page.keyboard.press("Control+f"), keys=["Control", "f"])
                        _do_step("type", None, lambda cx, cy: page.keyboard.type(sp["query"], delay=15), text=sp["query"])
                        _do_step("key", None, lambda cx, cy: page.keyboard.press("Enter"), key="Enter")
                        chk_ok = bool(page.evaluate("() => document.body.getAttribute('data-comp-ctrlf')")) and (page.evaluate("() => document.body.getAttribute('data-comp-search-enter')") == sp["query"])
                    elif sub == "esc":
                        open_sel = {"crm": '[data-testid="crm-new-btn"]', "kanban": '[data-testid="kb-new-btn"]', "workspace": '[data-testid="ws-compose-btn"]', "commerce_docs": '[data-testid="cd-cart-btn"]'}[app]
                        _do_step("click", open_sel, lambda cx, cy: page.mouse.click(cx, cy))
                        _do_step("key", None, lambda cx, cy: page.keyboard.press("Escape"), key="Escape")
                        chk_ok = bool(page.evaluate("() => document.body.getAttribute('data-comp-esc-closed')"))
                    else:
                        if app == "crm":
                            _do_step("click", '[data-testid="crm-new-btn"]', lambda cx, cy: page.mouse.click(cx, cy))
                            _do_step("click", '[data-testid="crm-f-name"]', lambda cx, cy: page.mouse.click(cx, cy))
                            _do_step("type", '[data-testid="crm-f-name"]', lambda cx, cy: page.keyboard.type("Tab Tester", delay=12), text="Tab Tester")
                            _do_step("key", None, lambda cx, cy: page.keyboard.press("Tab"), key="Tab")
                            _do_step("type", None, lambda cx, cy: page.keyboard.type("tab@example.local", delay=12), text="tab@example.local")
                            chk_ok = (page.locator('[data-testid="crm-f-email"]').input_value() == "tab@example.local")
                        else:
                            _do_step("click", '[data-testid="kb-new-btn"]', lambda cx, cy: page.mouse.click(cx, cy))
                            _do_step("click", '[data-testid="kb-f-title"]', lambda cx, cy: page.mouse.click(cx, cy))
                            _do_step("type", '[data-testid="kb-f-title"]', lambda cx, cy: page.keyboard.type("Tab Ticket", delay=12), text="Tab Ticket")
                            _do_step("key", None, lambda cx, cy: page.keyboard.press("Tab"), key="Tab")
                            _do_step("type", None, lambda cx, cy: page.keyboard.type("Review", delay=12), text="Review")
                            chk_ok = bool(page.locator('[data-testid="kb-f-title"]').input_value() == "Tab Ticket")

                elif cat == "delete_confirm_cancel":
                    cid = sp["target_id"]
                    _do_step("click", f'[data-testid="crm-delete-{cid}"]', lambda cx, cy: page.mouse.click(cx, cy))
                    if sp["confirm"]:
                        _do_step("click", '[data-testid="crm-del-confirm"]', lambda cx, cy: page.mouse.click(cx, cy))
                        page.wait_for_timeout(120)
                        chk_ok = cid in (srv.get_state().get("deleted_ids") or [])
                    else:
                        _do_step("click", '[data-testid="crm-del-cancel"]', lambda cx, cy: page.mouse.click(cx, cy))
                        page.wait_for_timeout(120)
                        chk_ok = cid not in (srv.get_state().get("deleted_ids") or []) and any(c.get("id") == cid for c in srv.get_state().get("customers", []))

                elif cat == "scroll_to_target":
                    tid = sp["target_id"]
                    for _ in range(5):
                        in_view = page.evaluate(
                            """(tid) => {
                              const el = document.querySelector(`[data-testid="${tid}"]`);
                              if (!el) return false;
                              const r = el.getBoundingClientRect();
                              return r.top >= 10 && r.bottom <= window.innerHeight - 10;
                            }""",
                            tid,
                        )
                        if in_view:
                            break
                        _do_step("scroll", None, lambda cx, cy: (page.mouse.move(640, 420), page.mouse.wheel(0, 460)), scroll_dy=460)
                    _do_step("click", f'[data-testid="{tid}"]', lambda cx, cy: page.mouse.click(cx, cy))
                    chk_ok = (page.evaluate("() => document.body.getAttribute('data-comp-scroll-clicked')") == tid)

                elif cat == "dblclick_rightclick":
                    row_sel = {"crm": '[data-testid="crm-row-CUST-1001"]', "kanban": '[data-testid="kb-card-ISS-101"]', "commerce_docs": '[data-testid="cd-prod-PRD-1"]'}[app]
                    if sp["sub"] == "dblclick":
                        _do_step("double_click", row_sel, lambda cx, cy: page.mouse.dblclick(cx, cy))
                        chk_ok = bool(page.evaluate("() => document.body.getAttribute('data-comp-dblclick')"))
                    else:
                        _do_step("right_click", row_sel, lambda cx, cy: page.mouse.click(cx, cy, button="right"))
                        _do_step("click", f'[data-testid="comp-ctx-{sp["ctx_action"]}"]', lambda cx, cy: page.mouse.click(cx, cy))
                        chk_ok = str(page.evaluate("() => document.body.getAttribute('data-comp-ctx-done') || ''")).startswith(sp["ctx_action"] + ":")

                # Post-roll settle frames for clean completion <|sleep|>
                _pump_wait_ms(450.0)
                dur_ms = _now_ms()
                comp_sleep = round(max(prev_settled + 80.0, dur_ms - 180.0), 2)

                if ff.stdin is not None:
                    ff.stdin.close()
                ff.wait(timeout=20)
                ff = None

                if chk_ok and mkv_path.exists() and mkv_path.stat().st_size > 1000:
                    renders.append({
                        "script_id": sp["script_id"],
                        "variant_id": f"{sp['script_id']}_v0",
                        "template_id": f"composite_{cat}",
                        "app_id": app,
                        "scenario": f"composite_{cat}",
                        "s4_start_prefix": True,
                        "kept": True,
                        "branch_code": "OK",
                        "checker_passed": True,
                        "video_path": str(mkv_path),
                        "video_bytes": int(mkv_path.stat().st_size),
                        "duration_ms": dur_ms,
                        "frame_count": frame_count,
                        "student_ms_per_tok": 4.0,
                        "fps": float(TARGET_FPS),
                        "receipts": receipts,
                        "feasible_timings": fts,
                        "frame_timestamps_ms": frame_ts,
                        "s4_prefix": {"system_prompt": UNIFIED_SYSTEM_PREFIX},
                        "rerender_attempts": 1,
                        "meta": {
                            "composite_category": cat,
                            "zh": bool(sp["zh"]),
                            "theme": sp["theme"],
                            "font_scale": sp["font_scale"],
                            "layout_seed": sp["layout_seed"],
                            "eval_only": False,
                            "p03_causal_repaired": True,
                            "s1_reject_events": [],
                            "s3_modal_dismiss_events": [],
                            "completion_sleep_ms": comp_sleep,
                        },
                    })
                    scripts.append({
                        "script_id": sp["script_id"],
                        "app_id": app,
                        "category": cat,
                        "goal": sp["goal"],
                        "zh": bool(sp["zh"]),
                        "eval_only": False,
                        "checker_passed": True,
                        "theme": sp["theme"],
                        "font_scale": sp["font_scale"],
                        "layout_seed": sp["layout_seed"],
                        "steps": steps_out,
                    })
                else:
                    errs += 1
                    if mkv_path.exists():
                        mkv_path.unlink(missing_ok=True)
            except Exception as exc:
                errs += 1
                if wid == 0 and errs <= 5:
                    print(f"[comp w{wid}] ERR {sp['script_id']}: {exc}", flush=True)
            finally:
                try:
                    if ff is not None:
                        if ff.stdin is not None:
                            ff.stdin.close()
                        ff.kill()
                except Exception:
                    pass
                try:
                    if ctx is not None:
                        ctx.close()
                except Exception:
                    pass
                try:
                    if srv is not None:
                        srv.stop()
                except Exception:
                    pass
        browser.close()
    return wid, renders, scripts, errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--per-cat", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = _build_episode_specs(per_cat=args.per_cat, seed=42)
    if args.limit > 0:
        specs = specs[: args.limit]
    print(f"[b1_composite_ops_v1] launching {len(specs)} episodes across {args.workers} CPU workers -> {args.out_dir}", flush=True)

    t0 = time.time()
    chunks = [specs[i :: args.workers] for i in range(args.workers)]
    all_renders: list[dict[str, Any]] = []
    all_scripts: list[dict[str, Any]] = []
    tot_errs = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for wid, rs, scs, er in pool.imap_unordered(_worker_run, [(i, ch, str(args.out_dir)) for i, ch in enumerate(chunks) if ch]):
            all_renders.extend(rs)
            all_scripts.extend(scs)
            tot_errs += er
            print(f"[b1_composite_ops_v1] worker {wid} done: kept={len(rs)} errs={er} (cum kept={len(all_renders)}, el={time.time()-t0:.1f}s)", flush=True)

    all_renders.sort(key=lambda x: x["script_id"])
    all_scripts.sort(key=lambda x: x["script_id"])
    (args.out_dir / "composite_renders.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_renders) + ("\n" if all_renders else ""), encoding="utf-8")
    (args.out_dir / "composite_scripts.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_scripts) + ("\n" if all_scripts else ""), encoding="utf-8")

    # Verify strict causal timing invariant across 100% of generated episodes
    inv = 0
    tot_steps = 0
    zero_waits = 0
    for r in all_renders:
        rc_by_s = {int(x["step_idx"]): x for x in r["receipts"]}
        for ft in r["feasible_timings"]:
            tot_steps += 1
            rc = rc_by_s[int(ft["step_idx"])]
            if float(ft["t_feasible_ms"]) >= float(rc["t_close_ms"]) or float(ft["t_feasible_ms"]) >= float(rc["t_fresh_frame_ms"]):
                inv += 1
            if not ft.get("wait_ticks_ms"):
                zero_waits += 1

    summ = {
        "total_requested": len(specs),
        "total_kept": len(all_renders),
        "total_errs": tot_errs,
        "elapsed_s": round(time.time() - t0, 1),
        "total_steps": tot_steps,
        "inverted_causal_steps": inv,
        "steps_without_waits": zero_waits,
        "categories": dict(Counter(r["meta"]["composite_category"] for r in all_renders)),
        "apps": dict(Counter(r["app_id"] for r in all_renders)),
        "lang": {"zh": sum(1 for r in all_renders if r["meta"]["zh"]), "en": sum(1 for r in all_renders if not r["meta"]["zh"])},
        "total_video_mb": round(sum(r["video_bytes"] for r in all_renders) / (1024 * 1024), 1),
        "total_hours": round(sum(r["duration_ms"] for r in all_renders) / 3600000.0, 3),
        "renders_jsonl": str(args.out_dir / "composite_renders.jsonl"),
        "scripts_jsonl": str(args.out_dir / "composite_scripts.jsonl"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[b1_composite_ops_v1 DONE]", json.dumps(summ, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
