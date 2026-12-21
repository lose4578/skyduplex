"""Shared CSS theme engine, S1/S3/S5 perturbation JS runtime, and visible-unoccluded DOM inspector."""

from __future__ import annotations

from .registry import THEME_PRESETS

# Strictly viewport-visible, unoccluded DOM/accessibility extractor executed by Phase 1.
# Returns elements with selector, a11y_id, role, name, text, bbox_norm [x1,y1,x2,y2], enabled, value.
VISIBLE_A11Y_JS = r"""
() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 704;
  const selectorQuery = [
    'button', 'a[href]', 'input', 'textarea', 'select',
    '[role="button"]', '[role="tab"]', '[role="menuitem"]',
    '[role="checkbox"]', '[role="option"]', '[data-testid]',
    '[contenteditable="true"]'
  ].join(',');
  const candidates = Array.from(document.querySelectorAll(selectorQuery));
  const seen = new Set();
  const out = [];

  for (const el of candidates) {
    if (seen.has(el)) continue;
    seen.add(el);
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) continue;
    // Must intersect viewport substantially
    const x1 = Math.max(0, rect.left);
    const y1 = Math.max(0, rect.top);
    const x2 = Math.min(vw, rect.right);
    const y2 = Math.min(vh, rect.bottom);
    if (x2 - x1 <= 2 || y2 - y1 <= 2) continue;

    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') < 0.05) continue;

    // Occlusion check at element center point
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const topEl = document.elementFromPoint(cx, cy);
    if (!topEl || (topEl !== el && !el.contains(topEl) && !topEl.contains(el))) {
      continue;
    }

    const testid = el.getAttribute('data-testid');
    const id = el.getAttribute('id');
    let sel = null;
    if (testid) sel = `[data-testid="${testid}"]`;
    else if (id) sel = `#${id}`;
    else sel = el.tagName.toLowerCase();

    const role = el.getAttribute('role') || (
      el.tagName === 'BUTTON' ? 'button' :
      el.tagName === 'A' ? 'link' :
      el.tagName === 'SELECT' ? 'combobox' :
      el.tagName === 'TEXTAREA' ? 'textbox' :
      el.tagName === 'INPUT' ? (el.type === 'checkbox' ? 'checkbox' : 'textbox') :
      'generic'
    );
    const rawText = (el.innerText || el.textContent || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().replace(/\s+/g, ' ').slice(0, 80);
    const name = (el.getAttribute('aria-label') || el.getAttribute('title') || rawText).slice(0, 80);

    out.push({
      selector: sel,
      a11y_id: testid || id || `${el.tagName.toLowerCase()}_${out.length}`,
      role: role,
      name: name,
      text: rawText,
      bbox_norm: [
        Number((x1 / vw).toFixed(4)),
        Number((y1 / vh).toFixed(4)),
        Number((x2 / vw).toFixed(4)),
        Number((y2 / vh).toFixed(4)),
      ],
      enabled: !el.disabled && el.getAttribute('aria-disabled') !== 'true',
      value: (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT') ? String(el.value || '').slice(0, 60) : null,
      tag: el.tagName.toLowerCase(),
    });
    if (out.length >= 160) break;
  }
  return out;
}
"""


def build_shared_css(theme_name: str = "light", font_scale: float = 1.0) -> str:
    t = THEME_PRESETS.get(theme_name, THEME_PRESETS["light"])
    base_px = round(14 * max(0.85, min(1.3, font_scale)), 1)
    return f"""
:root {{
  --bg: {t["bg"]};
  --surface: {t["surface"]};
  --surface2: {t["surface2"]};
  --border: {t["border"]};
  --text: {t["text"]};
  --muted: {t["muted"]};
  --accent: {t["accent"]};
  --accent-hover: {t["accent_hover"]};
  --danger: {t["danger"]};
  --ok: {t["ok"]};
  --warn: {t["warn"]};
  --warn-bg: {t["warn_bg"]};
  --font-size: {base_px}px;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  width: 100%; height: 100%;
  background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: var(--font-size);
  line-height: 1.4;
  overflow-x: hidden;
}}
.topbar {{
  height: 50px; background: var(--surface); border-bottom: 1px solid var(--border);
  display: flex; align-items: center; justify-content: space-between; padding: 0 16px;
  gap: 12px;
}}
.brand {{ font-weight: 700; font-size: 1.08em; display: flex; align-items: center; gap: 8px; }}
.brand-dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--accent); display: inline-block; }}
.container {{ padding: 14px 16px; max-width: 100%; }}
.card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px 14px;
}}
.row {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
.spacer {{ flex: 1; }}
button, .btn {{
  font-family: inherit; font-size: 0.92em; padding: 6px 12px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
  cursor: pointer; transition: background 0.1s;
}}
button:hover {{ background: var(--surface2); }}
button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
button.primary:hover {{ background: var(--accent-hover); }}
button.danger {{ background: var(--danger); color: #fff; border-color: var(--danger); }}
button.sm {{ padding: 3px 8px; font-size: 0.85em; }}
button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
input, select, textarea {{
  font-family: inherit; font-size: 0.92em; padding: 6px 9px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
}}
input:focus, select:focus, textarea:focus {{ outline: 2px solid var(--accent); outline-offset: -1px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.92em; }}
th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{ background: var(--surface2); font-weight: 600; cursor: pointer; user-select: none; }}
tr:hover td {{ background: var(--surface2); }}
.badge {{
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.78em; font-weight: 600;
  border: 1px solid var(--border); background: var(--surface2);
}}
.badge.ok {{ color: var(--ok); border-color: var(--ok); }}
.badge.warn {{ color: var(--warn); background: var(--warn-bg); border-color: var(--warn); }}
.badge.danger {{ color: var(--danger); border-color: var(--danger); }}
.badge.info {{ color: var(--accent); border-color: var(--accent); }}
.muted {{ color: var(--muted); font-size: 0.88em; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }}
.kpi-val {{ font-size: 1.55em; font-weight: 700; margin-top: 2px; }}
.modal-backdrop {{
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.45);
  display: none; align-items: center; justify-content: center; z-index: 900;
}}
.modal-backdrop.open {{ display: flex; }}
.modal {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 18px 20px; width: 460px; max-width: 92vw; box-shadow: 0 18px 40px rgba(0,0,0,0.28);
}}
.modal h3 {{ margin: 0 0 10px 0; font-size: 1.15em; }}
.field {{ margin-bottom: 10px; display: flex; flex-direction: column; gap: 4px; }}
.field label {{ font-size: 0.86em; font-weight: 600; color: var(--muted); }}
.error-text {{ color: var(--danger); font-size: 0.84em; min-height: 16px; }}
.toast-container {{
  position: fixed; bottom: 14px; right: 14px; display: flex; flex-direction: column; gap: 6px; z-index: 800;
}}
.toast {{
  background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 6px; padding: 8px 12px; font-size: 0.88em; box-shadow: 0 6px 18px rgba(0,0,0,0.16);
}}
.s1-banner {{
  display: none; background: var(--warn-bg); border-bottom: 2px solid var(--warn);
  padding: 14px 16px; font-weight: 600; align-items: center; justify-content: space-between;
}}
.s1-banner.open {{ display: flex; }}
.farm-spinner {{
  display: none; width: 20px; height: 20px; border-radius: 50%;
  border: 3px solid var(--border); border-top-color: var(--accent);
}}
.farm-spinner.active {{ display: inline-block; }}
.blink-cursor {{
  display: inline-block; width: 2px; height: 1.1em; background: var(--text);
  vertical-align: text-bottom; margin-left: 1px;
}}
.blink-cursor.off {{ opacity: 0; }}
.benign-chip {{
  font-size: 0.78em; padding: 2px 6px; border-radius: 4px; background: var(--surface2);
  color: var(--muted); border: 1px solid var(--border);
}}
.loading-overlay {{
  display: none; position: fixed; top: 54px; right: 18px; background: var(--surface);
  border: 1px solid var(--border); padding: 6px 10px; border-radius: 6px;
  font-size: 0.82em; z-index: 700; align-items: center; gap: 6px;
}}
.loading-overlay.open {{ display: flex; }}
"""


SHARED_RUNTIME_JS = r"""
window.__farm = (function() {
  let spinnerTimer = null;
  let spinnerPhase = 0;
  let cursorTimer = null;
  let lastEventSeq = 0;
  let noopProb = 0.0;

  function toast(msg, kind) {
    const c = document.getElementById('toast-container');
    if (!c) return;
    const el = document.createElement('div');
    el.className = 'toast';
    if (kind === 'danger') el.style.borderLeftColor = 'var(--danger)';
    if (kind === 'ok') el.style.borderLeftColor = 'var(--ok)';
    if (kind === 'warn') el.style.borderLeftColor = 'var(--warn)';
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => { if (el.parentNode) el.parentNode.removeChild(el); }, 4200);
  }

  function setBusy(flag) {
    const ov = document.getElementById('loading-overlay');
    if (ov) ov.classList.toggle('open', !!flag);
  }

  async function api(path, method, body) {
    setBusy(true);
    try {
      const opts = { method: method || 'GET', headers: { 'Content-Type': 'application/json' } };
      if (body !== undefined) opts.body = JSON.stringify(body);
      const r = await fetch(path, opts);
      const data = await r.json();
      if (!r.ok) {
        throw new Error(data.error || ('HTTP ' + r.status));
      }
      return data;
    } finally {
      setBusy(false);
    }
  }

  function showS1Shift(heightPx, text) {
    const b = document.getElementById('s1-banner');
    if (!b) return;
    b.style.minHeight = (heightPx || 68) + 'px';
    const msg = document.getElementById('s1-banner-text');
    if (msg) msg.textContent = text || 'Urgent workspace announcement shifted page layout.';
    b.classList.add('open');
  }

  function hideS1Shift() {
    const b = document.getElementById('s1-banner');
    if (b) b.classList.remove('open');
  }

  function showS3Modal(tpl) {
    const bd = document.getElementById('s3-modal-backdrop');
    if (!bd) return;
    document.getElementById('s3-modal-title').textContent = tpl.title || 'Notice';
    document.getElementById('s3-modal-body').textContent = tpl.body || '';
    const pBtn = document.getElementById('s3-modal-primary');
    const sBtn = document.getElementById('s3-modal-secondary');
    pBtn.textContent = tpl.primary_label || 'OK';
    sBtn.textContent = tpl.secondary_label || 'Dismiss';
    pBtn.style.background = tpl.accent_color || 'var(--accent)';
    pBtn.style.borderColor = tpl.accent_color || 'var(--accent)';
    bd.setAttribute('data-template-id', tpl.template_id || 'generic');
    bd.classList.add('open');
  }

  function hideS3Modal() {
    const bd = document.getElementById('s3-modal-backdrop');
    if (bd) bd.classList.remove('open');
  }

  function setBenignCorner(text) {
    const el = document.getElementById('benign-corner-chip');
    if (el) el.textContent = text;
  }

  function startSpinner(phases, freqHz) {
    stopSpinner();
    const sp = document.getElementById('s5-spinner');
    if (!sp) return;
    const n = Math.max(3, Math.min(8, phases || 6));
    const hz = Math.max(1, Math.min(12, freqHz || 6));
    sp.classList.add('active');
    spinnerPhase = 0;
    spinnerTimer = setInterval(() => {
      spinnerPhase = (spinnerPhase + 1) % n;
      const deg = Math.round((360 / n) * spinnerPhase);
      sp.style.transform = `rotate(${deg}deg)`;
    }, Math.round(1000 / hz));
  }

  function stopSpinner() {
    if (spinnerTimer) { clearInterval(spinnerTimer); spinnerTimer = null; }
    const sp = document.getElementById('s5-spinner');
    if (sp) { sp.classList.remove('active'); sp.style.transform = 'rotate(0deg)'; }
  }

  function startCursorBlink(periodMs) {
    stopCursorBlink();
    const half = Math.round((periodMs || 530) / 2);
    cursorTimer = setInterval(() => {
      document.querySelectorAll('.blink-cursor').forEach(el => el.classList.toggle('off'));
    }, half);
  }

  function stopCursorBlink() {
    if (cursorTimer) { clearInterval(cursorTimer); cursorTimer = null; }
    document.querySelectorAll('.blink-cursor').forEach(el => el.classList.remove('off'));
  }

  function triggerScrollStorm(deltaPx) {
    const target = Math.max(0, window.scrollY + (deltaPx || 320));
    window.scrollTo({ top: target, behavior: 'instant' });
    setTimeout(() => { window.scrollTo({ top: Math.max(0, target - 180), behavior: 'instant' }); }, 140);
    setTimeout(() => { window.scrollTo({ top: 0, behavior: 'instant' }); }, 280);
  }

  async function pollPerturbations() {
    try {
      const r = await fetch('/__farm__/perturb_state?since=' + lastEventSeq);
      if (!r.ok) return;
      const data = await r.json();
      noopProb = data.noop_prob || 0.0;
      const cmds = data.commands || [];
      for (const cmd of cmds) {
        lastEventSeq = Math.max(lastEventSeq, cmd.seq || 0);
        if (cmd.kind === 's1_shift') showS1Shift(cmd.height_px, cmd.text);
        else if (cmd.kind === 's1_clear') hideS1Shift();
        else if (cmd.kind === 's3_modal') showS3Modal(cmd.template || {});
        else if (cmd.kind === 's3_clear') hideS3Modal();
        else if (cmd.kind === 'benign_corner') setBenignCorner(cmd.text || ('Sync ' + cmd.seq));
        else if (cmd.kind === 'spinner_start') startSpinner(cmd.phases, cmd.freq_hz);
        else if (cmd.kind === 'spinner_stop') stopSpinner();
        else if (cmd.kind === 'cursor_start') startCursorBlink(cmd.period_ms || 530);
        else if (cmd.kind === 'cursor_stop') stopCursorBlink();
        else if (cmd.kind === 'scroll_storm') triggerScrollStorm(cmd.delta_px);
      }
    } catch (_) {}
  }

  function init() {
    const pBtn = document.getElementById('s3-modal-primary');
    const sBtn = document.getElementById('s3-modal-secondary');
    if (pBtn) pBtn.addEventListener('click', () => {
      hideS3Modal();
      fetch('/__farm__/event', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({kind:'s3_dismissed', button:'primary'}) }).catch(()=>{});
    });
    if (sBtn) sBtn.addEventListener('click', () => {
      hideS3Modal();
      fetch('/__farm__/event', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({kind:'s3_dismissed', button:'secondary'}) }).catch(()=>{});
    });
    const s1Btn = document.getElementById('s1-banner-close');
    if (s1Btn) s1Btn.addEventListener('click', hideS1Shift);
    startCursorBlink(530);
    setInterval(pollPerturbations, 60);
  }

  return {
    toast, setBusy, api, showS1Shift, hideS1Shift, showS3Modal, hideS3Modal,
    setBenignCorner, startSpinner, stopSpinner, startCursorBlink, stopCursorBlink,
    triggerScrollStorm, init, shouldNoop: () => Math.random() < noopProb
  };
})();
document.addEventListener('DOMContentLoaded', () => window.__farm.init());
"""


def build_layout_jitter_assets(layout_seed: int | None) -> tuple[str, str]:
    """Return (extra_css, extra_js) for deterministic anti-memorization layout jitter.

    When `layout_seed is None`, returns ("", "") so default rendering is 100% unchanged.
    """
    if layout_seed is None:
        return "", ""
    import random as _random

    rng = _random.Random(f"layout_jitter:{layout_seed}")
    header_pad_x = rng.randint(8, 36)
    header_pad_y = rng.randint(0, 12)
    topbar_h = 50 + rng.randint(0, 22)
    cont_pad_top = rng.randint(8, 36)
    cont_pad_x = rng.randint(8, 44)
    sidebar_w = rng.randint(180, 280)
    grid_gap = rng.randint(6, 22)
    modal_dx = rng.randint(-60, 60)
    modal_dy = rng.randint(-40, 40)
    row_pad_y = rng.randint(5, 11)
    shift_x = rng.randint(0, 32)
    modal_align = rng.choice(["center", "flex-start", "flex-end"])
    extra_css = f"""
/* Anti-memorization layout_seed={layout_seed} */
.topbar {{ height: {topbar_h}px; padding: {header_pad_y}px {header_pad_x}px; }}
.container {{ padding: {cont_pad_top}px {cont_pad_x}px {cont_pad_top}px {cont_pad_x + shift_x}px; gap: {grid_gap}px; }}
.kpi-grid {{ gap: {grid_gap}px; }}
#kb-board, #cd-product-grid, #cd-docs-view {{ gap: {grid_gap}px !important; }}
.container[style*="grid-template-columns:190px 1fr"] {{ grid-template-columns: {sidebar_w}px 1fr !important; }}
th, td {{ padding: {row_pad_y}px {rng.randint(7, 14)}px; }}
.modal {{ transform: translate({modal_dx}px, {modal_dy}px); }}
.modal-backdrop {{ justify-content: {modal_align}; padding: 0 68px; }}
"""
    # Deterministic row-order shuffle executed once initial table populates (keeps IDs intact!)
    extra_js = f"""
(function() {{
  const seed0 = {int(layout_seed) & 0x7FFFFFFF};
  function lcg(s) {{ return (Math.imul(s, 1664525) + 1013904223) >>> 0; }}
  function shuffleChildren(selector, s) {{
    const el = document.querySelector(selector);
    if (!el || el.children.length < 2 || el.dataset.jitterDone === '1') return;
    const kids = Array.from(el.children);
    let cur = s;
    for (let i = kids.length - 1; i > 0; i--) {{
      cur = lcg(cur);
      const j = cur % (i + 1);
      const tmp = kids[i]; kids[i] = kids[j]; kids[j] = tmp;
    }}
    kids.forEach(k => el.appendChild(k));
    el.dataset.jitterDone = '1';
  }}
  let tries = 0;
  const timer = setInterval(() => {{
    tries++;
    shuffleChildren('#crm-tbody', lcg(seed0 + 1));
    shuffleChildren('#ws-mail-tbody', lcg(seed0 + 2));
    shuffleChildren('#cd-product-grid', lcg(seed0 + 3));
    if (tries >= 20) clearInterval(timer);
  }}, 120);
}})();
"""
    return extra_css, extra_js


def wrap_page(
    title: str,
    body_html: str,
    app_js: str,
    theme_name: str = "light",
    font_scale: float = 1.0,
    layout_seed: int | None = None,
) -> str:
    css = build_shared_css(theme_name=theme_name, font_scale=font_scale)
    jitter_css, jitter_js = build_layout_jitter_assets(layout_seed)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{css}{jitter_css}</style>
</head>
<body>
<div id="s1-banner" class="s1-banner" data-testid="s1-banner" role="alert">
  <span id="s1-banner-text">Workspace notice</span>
  <button id="s1-banner-close" data-testid="s1-banner-close" class="sm">Dismiss</button>
</div>
<div class="topbar">
  <div class="brand"><span class="brand-dot"></span><span>{title}</span></div>
  <div class="row">
    <span id="s5-spinner" class="farm-spinner" data-testid="s5-spinner" aria-label="loading"></span>
    <span id="benign-corner-chip" class="benign-chip" data-testid="benign-corner-chip">Synced</span>
    <span class="blink-cursor" aria-hidden="true"></span>
  </div>
</div>
<div id="loading-overlay" class="loading-overlay" data-testid="loading-overlay"><span>Loading...</span></div>
{body_html}
<div id="s3-modal-backdrop" class="modal-backdrop" data-testid="s3-modal" role="dialog" aria-modal="true">
  <div class="modal">
    <h3 id="s3-modal-title">Alert</h3>
    <p id="s3-modal-body"></p>
    <div class="row" style="justify-content:flex-end; margin-top:14px;">
      <button id="s3-modal-secondary" data-testid="s3-modal-secondary">Dismiss</button>
      <button id="s3-modal-primary" data-testid="s3-modal-primary" class="primary">OK</button>
    </div>
  </div>
</div>
<div id="toast-container" class="toast-container" data-testid="toast-container"></div>
<script>{SHARED_RUNTIME_JS}</script>
<script>{app_js}</script>
{f'<script>{jitter_js}</script>' if jitter_js else ''}
</body>
</html>"""
