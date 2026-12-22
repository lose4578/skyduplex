"""HTML/JS frontends for the 2 STRICTLY HELD-OUT eval-only apps: file_manager, code_review."""

from __future__ import annotations

from .ui_shared import wrap_page


def render_file_manager_page(theme_name: str = "slate", font_scale: float = 1.0) -> str:
    body = r"""
<div class="container">
  <div class="card" style="margin-bottom:10px;">
    <div class="row">
      <button id="fm-up-btn" data-testid="fm-up-btn" class="sm">Up</button>
      <span class="badge info" id="fm-breadcrumb" data-testid="fm-breadcrumb">/</span>
      <input id="fm-search" data-testid="fm-search" type="text" placeholder="Filter files..." style="width:200px;">
      <div class="spacer"></div>
      <input id="fm-new-folder-name" data-testid="fm-new-folder-name" type="text" placeholder="New folder name" style="width:160px;">
      <button id="fm-new-folder-btn" data-testid="fm-new-folder-btn" class="primary sm">+ Folder</button>
    </div>
  </div>
  <div style="display:grid; grid-template-columns:1.6fr 1fr; gap:12px;">
    <div class="card">
      <table>
        <thead><tr><th>ID</th><th>Name</th><th>Kind</th><th>Size</th><th>Modified</th><th>Actions</th></tr></thead>
        <tbody id="fm-tbody"></tbody>
      </table>
    </div>
    <div class="card" id="fm-preview">
      <h3 style="margin-top:0;">Preview / Properties</h3>
      <div id="fm-preview-body" class="muted">Select a file to inspect.</div>
    </div>
  </div>
</div>

<div id="fm-rename-modal" class="modal-backdrop" data-testid="fm-rename-modal" role="dialog">
  <div class="modal">
    <h3>Rename Item</h3>
    <div class="field"><label>New Name *</label><input id="fm-rename-input" data-testid="fm-rename-input" type="text"></div>
    <div class="row" style="justify-content:flex-end;">
      <button id="fm-rename-cancel" data-testid="fm-rename-cancel">Cancel</button>
      <button id="fm-rename-save" data-testid="fm-rename-save" class="primary">Rename</button>
    </div>
  </div>
</div>
"""
    js = r"""
(function() {
  let state = { items: [] };
  let cwd = '/';
  let renameId = null;

  function render() {
    document.getElementById('fm-breadcrumb').textContent = cwd;
    const q = document.getElementById('fm-search').value.trim().toLowerCase();
    const list = state.items.filter(x => x.path === cwd && (!q || x.name.toLowerCase().includes(q)));
    document.getElementById('fm-tbody').innerHTML = list.map(x => `
      <tr data-testid="fm-row-${x.id}">
        <td class="muted"><code>${x.id}</code></td>
        <td><a href="#" data-testid="fm-open-${x.id}" onclick="window.__fmOpen('${x.id}');return false;">${x.kind === 'folder' ? '📁 ' : '📄 '}${x.name}</a></td>
        <td><span class="badge">${x.kind}</span></td>
        <td>${x.kind === 'folder' ? '-' : (x.size + ' KB')}</td>
        <td class="muted">${x.modified}</td>
        <td>
          <button class="sm" data-testid="fm-rename-${x.id}" onclick="window.__fmRename('${x.id}')">Rename</button>
          <button class="sm danger" data-testid="fm-del-${x.id}" onclick="window.__fmDel('${x.id}')">Delete</button>
        </td>
      </tr>`).join('') || '<tr><td colspan="6" class="muted">Folder is empty.</td></tr>';
  }

  async function load() {
    state = await window.__farm.api('/api/fm/items');
    render();
  }

  window.__fmOpen = id => {
    const it = state.items.find(x => x.id === id);
    if (!it) return;
    if (it.kind === 'folder') { cwd = (cwd === '/' ? '' : cwd) + '/' + it.name; render(); }
    else {
      document.getElementById('fm-preview-body').innerHTML = `<strong>${it.name}</strong><pre style="white-space:pre-wrap; background:var(--surface2); padding:8px; border-radius:6px;">${it.content || '(empty)'}</pre>`;
    }
  };
  window.__fmRename = id => {
    const it = state.items.find(x => x.id === id);
    if (!it) return;
    renameId = id;
    document.getElementById('fm-rename-input').value = it.name;
    document.getElementById('fm-rename-modal').classList.add('open');
  };
  window.__fmDel = async id => {
    await window.__farm.api('/api/fm/items/' + id, 'DELETE');
    window.__farm.toast('Deleted ' + id, 'danger');
    await load();
  };

  document.getElementById('fm-up-btn').addEventListener('click', () => {
    if (cwd === '/') return;
    const parts = cwd.split('/').filter(Boolean);
    parts.pop();
    cwd = '/' + parts.join('/');
    render();
  });
  document.getElementById('fm-search').addEventListener('input', render);
  document.getElementById('fm-new-folder-btn').addEventListener('click', async () => {
    const name = document.getElementById('fm-new-folder-name').value.trim();
    if (!name) return;
    await window.__farm.api('/api/fm/folders', 'POST', { name, path: cwd });
    document.getElementById('fm-new-folder-name').value = '';
    window.__farm.toast('Created folder ' + name, 'ok');
    await load();
  });
  document.getElementById('fm-rename-cancel').addEventListener('click', () => document.getElementById('fm-rename-modal').classList.remove('open'));
  document.getElementById('fm-rename-save').addEventListener('click', async () => {
    const name = document.getElementById('fm-rename-input').value.trim();
    if (!renameId || !name) return;
    await window.__farm.api('/api/fm/items/' + renameId, 'PUT', { name });
    document.getElementById('fm-rename-modal').classList.remove('open');
    window.__farm.toast('Renamed to ' + name, 'ok');
    await load();
  });
  load();
})();
"""
    return wrap_page("LocalVault File Manager [EVAL ONLY]", body, js, theme_name=theme_name, font_scale=font_scale)


def render_code_review_page(theme_name: str = "dark", font_scale: float = 1.0) -> str:
    body = r"""
<div class="container" style="display:grid; grid-template-columns:300px 1fr; gap:12px;">
  <div class="card">
    <div class="row" style="margin-bottom:8px;">
      <select id="cr-status-filter" data-testid="cr-status-filter" style="flex:1;">
        <option value="">All PRs</option><option>Open</option><option>Merged</option>
      </select>
    </div>
    <div id="cr-pr-list" style="display:flex; flex-direction:column; gap:6px;"></div>
  </div>
  <div class="card" id="cr-detail">
    <div class="row" style="justify-content:space-between; margin-bottom:8px;">
      <h3 id="cr-title" style="margin:0;">Select a Pull Request</h3>
      <div class="row">
        <button id="cr-approve-btn" data-testid="cr-approve-btn" class="sm">Approve</button>
        <button id="cr-changes-btn" data-testid="cr-changes-btn" class="sm">Request Changes</button>
        <button id="cr-merge-btn" data-testid="cr-merge-btn" class="primary sm">Merge PR</button>
      </div>
    </div>
    <div id="cr-meta" class="muted" style="margin-bottom:10px;"></div>
    <pre id="cr-diff" style="background:var(--surface2); padding:10px; border-radius:6px; overflow-x:auto; font-size:0.88em;"></pre>
    <div style="margin-top:10px;">
      <strong>Review Comments</strong>
      <div id="cr-comments" style="margin:6px 0; display:flex; flex-direction:column; gap:4px;"></div>
      <div class="row">
        <input id="cr-comment-input" data-testid="cr-comment-input" type="text" placeholder="Add review comment..." style="flex:1;">
        <button id="cr-comment-btn" data-testid="cr-comment-btn" class="sm">Post</button>
      </div>
    </div>
  </div>
</div>
"""
    js = r"""
(function() {
  let state = { prs: [] };
  let activeId = 'PR-201';

  function render() {
    const sf = document.getElementById('cr-status-filter').value;
    const prs = state.prs.filter(p => !sf || p.status === sf);
    document.getElementById('cr-pr-list').innerHTML = prs.map(p => `
      <div class="card" data-testid="cr-item-${p.id}" style="padding:8px; cursor:pointer; border-color:${p.id === activeId ? 'var(--accent)' : 'var(--border)'};" onclick="window.__crSelect('${p.id}')">
        <div class="row" style="justify-content:space-between;">
          <strong>${p.id}</strong>
          <span class="badge ${p.ci === 'Passing' ? 'ok' : 'danger'}">${p.ci}</span>
        </div>
        <div style="font-size:0.9em; margin:4px 0;">${p.title}</div>
        <div class="muted">${p.status} · ${p.review_state}</div>
      </div>`).join('');

    const pr = state.prs.find(p => p.id === activeId) || prs[0];
    if (!pr) return;
    activeId = pr.id;
    document.getElementById('cr-title').textContent = `${pr.id}: ${pr.title}`;
    document.getElementById('cr-meta').textContent = `author=${pr.author} | branch=${pr.branch} | status=${pr.status} | review=${pr.review_state} | CI=${pr.ci}`;
    document.getElementById('cr-diff').textContent = pr.files.map(f => `--- ${f.path}\n${f.diff}`).join('\n\n');
    document.getElementById('cr-comments').innerHTML = (pr.comments || []).map(c =>
      `<div class="card" style="padding:6px 8px; font-size:0.86em;"><strong>${c.author}:</strong> ${c.text}</div>`
    ).join('') || '<div class="muted">No comments.</div>';
    document.getElementById('cr-merge-btn').disabled = pr.status === 'Merged' || pr.ci !== 'Passing';
  }

  async function load() {
    state = await window.__farm.api('/api/cr/prs');
    render();
  }

  window.__crSelect = id => { activeId = id; render(); };
  document.getElementById('cr-status-filter').addEventListener('change', render);
  document.getElementById('cr-approve-btn').addEventListener('click', async () => {
    await window.__farm.api('/api/cr/prs/' + activeId, 'PUT', { review_state: 'Approved' });
    window.__farm.toast('Approved ' + activeId, 'ok');
    await load();
  });
  document.getElementById('cr-changes-btn').addEventListener('click', async () => {
    await window.__farm.api('/api/cr/prs/' + activeId, 'PUT', { review_state: 'Changes Requested' });
    window.__farm.toast('Requested changes on ' + activeId, 'warn');
    await load();
  });
  document.getElementById('cr-merge-btn').addEventListener('click', async () => {
    await window.__farm.api('/api/cr/prs/' + activeId + '/merge', 'POST', {});
    window.__farm.toast('Merged ' + activeId, 'ok');
    await load();
  });
  document.getElementById('cr-comment-btn').addEventListener('click', async () => {
    const text = document.getElementById('cr-comment-input').value.trim();
    if (!text) return;
    await window.__farm.api('/api/cr/prs/' + activeId + '/comments', 'POST', { author: 'reviewer', text });
    document.getElementById('cr-comment-input').value = '';
    await load();
  });
  load();
})();
"""
    return wrap_page("PatchDock PR Review IDE [EVAL ONLY]", body, js, theme_name=theme_name, font_scale=font_scale)
