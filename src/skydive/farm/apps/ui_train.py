"""HTML/JS frontends for the 4 training apps: crm, kanban, workspace, commerce_docs."""

from __future__ import annotations

from .ui_shared import wrap_page


def render_crm_page(theme_name: str = "light", font_scale: float = 1.0) -> str:
    body = r"""
<div class="container">
  <div class="kpi-grid">
    <div class="card"><div class="muted">Total Accounts</div><div class="kpi-val" id="kpi-total">0</div></div>
    <div class="card"><div class="muted">Active</div><div class="kpi-val" id="kpi-active">0</div></div>
    <div class="card"><div class="muted">Pending Review</div><div class="kpi-val" id="kpi-pending">0</div></div>
    <div class="card"><div class="muted">Total MRR</div><div class="kpi-val" id="kpi-mrr">$0</div></div>
  </div>
  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <input id="crm-search" data-testid="crm-search" type="text" placeholder="Search name, company, email..." style="width:260px;">
      <select id="crm-status-filter" data-testid="crm-status-filter">
        <option value="">All Statuses</option>
        <option value="Active">Active</option>
        <option value="Pending">Pending</option>
        <option value="Inactive">Inactive</option>
        <option value="Churned">Churned</option>
      </select>
      <select id="crm-tier-filter" data-testid="crm-tier-filter">
        <option value="">All Tiers</option>
        <option value="Enterprise">Enterprise</option>
        <option value="Pro">Pro</option>
        <option value="Starter">Starter</option>
      </select>
      <div class="spacer"></div>
      <button id="crm-new-btn" data-testid="crm-new-btn" class="primary">+ New Customer</button>
    </div>
    <table>
      <thead>
        <tr>
          <th data-sort="id" data-testid="sort-id">ID</th>
          <th data-sort="name" data-testid="sort-name">Name</th>
          <th data-sort="company" data-testid="sort-company">Company</th>
          <th data-sort="tier" data-testid="sort-tier">Tier</th>
          <th data-sort="status" data-testid="sort-status">Status</th>
          <th data-sort="mrr" data-testid="sort-mrr">MRR</th>
          <th data-sort="owner" data-testid="sort-owner">Owner</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody id="crm-tbody"></tbody>
    </table>
    <div class="row" style="margin-top:10px; justify-content:space-between;">
      <span class="muted" id="crm-page-info">Page 1 of 1</span>
      <div class="row">
        <button id="crm-prev-page" data-testid="crm-prev-page" class="sm">Prev</button>
        <button id="crm-next-page" data-testid="crm-next-page" class="sm">Next</button>
      </div>
    </div>
  </div>
</div>

<div id="crm-modal" class="modal-backdrop" data-testid="crm-modal" role="dialog">
  <div class="modal">
    <h3 id="crm-modal-title">New Customer</h3>
    <div class="field"><label>Full Name *</label><input id="crm-f-name" data-testid="crm-f-name" type="text"></div>
    <div class="field"><label>Email *</label><input id="crm-f-email" data-testid="crm-f-email" type="email"></div>
    <div class="field"><label>Company *</label><input id="crm-f-company" data-testid="crm-f-company" type="text"></div>
    <div class="row">
      <div class="field" style="flex:1;"><label>Tier</label>
        <select id="crm-f-tier" data-testid="crm-f-tier"><option>Enterprise</option><option>Pro</option><option>Starter</option></select>
      </div>
      <div class="field" style="flex:1;"><label>Status</label>
        <select id="crm-f-status" data-testid="crm-f-status"><option>Active</option><option>Pending</option><option>Inactive</option><option>Churned</option></select>
      </div>
    </div>
    <div class="row">
      <div class="field" style="flex:1;"><label>MRR ($)</label><input id="crm-f-mrr" data-testid="crm-f-mrr" type="number" min="0" value="299"></div>
      <div class="field" style="flex:1;"><label>Owner</label>
        <select id="crm-f-owner" data-testid="crm-f-owner"><option>Sarah</option><option>Devon</option><option>Lin</option><option>Marco</option></select>
      </div>
    </div>
    <div class="field"><label>Notes</label><input id="crm-f-notes" data-testid="crm-f-notes" type="text"></div>
    <div id="crm-f-error" class="error-text" data-testid="crm-f-error"></div>
    <div class="row" style="justify-content:flex-end; margin-top:8px;">
      <button id="crm-modal-cancel" data-testid="crm-modal-cancel">Cancel</button>
      <button id="crm-modal-save" data-testid="crm-modal-save" class="primary">Save Customer</button>
    </div>
  </div>
</div>

<div id="crm-del-modal" class="modal-backdrop" data-testid="crm-del-modal" role="dialog">
  <div class="modal">
    <h3>Confirm Delete Customer</h3>
    <p id="crm-del-text">Permanently delete this customer record?</p>
    <div class="row" style="justify-content:flex-end; margin-top:12px;">
      <button id="crm-del-cancel" data-testid="crm-del-cancel">Cancel</button>
      <button id="crm-del-confirm" data-testid="crm-del-confirm" class="danger">Confirm Delete</button>
    </div>
  </div>
</div>
"""
    js = r"""
(function() {
  let state = { customers: [] };
  let page = 1;
  const pageSize = 8;
  let sortKey = 'id';
  let sortDir = 1;
  let editId = null;
  let deleteId = null;

  function statusBadge(s) {
    const cls = s === 'Active' ? 'ok' : (s === 'Pending' ? 'warn' : (s === 'Churned' ? 'danger' : ''));
    return `<span class="badge ${cls}">${s}</span>`;
  }

  function filtered() {
    const q = document.getElementById('crm-search').value.trim().toLowerCase();
    const st = document.getElementById('crm-status-filter').value;
    const tr = document.getElementById('crm-tier-filter').value;
    return state.customers.filter(c => {
      if (st && c.status !== st) return false;
      if (tr && c.tier !== tr) return false;
      if (q && !(c.name + ' ' + c.company + ' ' + c.email + ' ' + c.id).toLowerCase().includes(q)) return false;
      return true;
    }).sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey];
      if (typeof av === 'number' && typeof bv === 'number') return (av - bv) * sortDir;
      return String(av).localeCompare(String(bv)) * sortDir;
    });
  }

  function render() {
    const cs = state.customers;
    document.getElementById('kpi-total').textContent = cs.length;
    document.getElementById('kpi-active').textContent = cs.filter(c => c.status === 'Active').length;
    document.getElementById('kpi-pending').textContent = cs.filter(c => c.status === 'Pending').length;
    const mrr = cs.filter(c => c.status !== 'Churned').reduce((a, c) => a + (Number(c.mrr) || 0), 0);
    document.getElementById('kpi-mrr').textContent = '$' + mrr.toLocaleString();

    const rows = filtered();
    const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));
    page = Math.min(page, totalPages);
    const slice = rows.slice((page - 1) * pageSize, page * pageSize);
    const tb = document.getElementById('crm-tbody');
    tb.innerHTML = slice.map(c => `
      <tr data-testid="crm-row-${c.id}">
        <td>${c.id}</td>
        <td><strong>${c.name}</strong><div class="muted">${c.email}</div></td>
        <td>${c.company}</td>
        <td><span class="badge info">${c.tier}</span></td>
        <td>${statusBadge(c.status)}</td>
        <td>$${c.mrr}</td>
        <td>${c.owner}</td>
        <td>
          <button class="sm" data-testid="crm-edit-${c.id}" onclick="window.__crmEdit('${c.id}')">Edit</button>
          <button class="sm danger" data-testid="crm-delete-${c.id}" onclick="window.__crmDel('${c.id}')">Delete</button>
        </td>
      </tr>`).join('') || '<tr><td colspan="8" class="muted">No matching customers.</td></tr>';
    document.getElementById('crm-page-info').textContent = `Page ${page} of ${totalPages} (${rows.length} rows)`;
    document.getElementById('crm-prev-page').disabled = page <= 1;
    document.getElementById('crm-next-page').disabled = page >= totalPages;
  }

  async function load() {
    state = await window.__farm.api('/api/crm/customers');
    render();
  }

  function openEdit(c) {
    editId = c ? c.id : null;
    document.getElementById('crm-modal-title').textContent = c ? ('Edit ' + c.id) : 'New Customer';
    document.getElementById('crm-f-name').value = c ? c.name : '';
    document.getElementById('crm-f-email').value = c ? c.email : '';
    document.getElementById('crm-f-company').value = c ? c.company : '';
    document.getElementById('crm-f-tier').value = c ? c.tier : 'Pro';
    document.getElementById('crm-f-status').value = c ? c.status : 'Active';
    document.getElementById('crm-f-mrr').value = c ? c.mrr : 299;
    document.getElementById('crm-f-owner').value = c ? c.owner : 'Sarah';
    document.getElementById('crm-f-notes').value = c ? (c.notes || '') : '';
    document.getElementById('crm-f-error').textContent = '';
    document.getElementById('crm-modal').classList.add('open');
  }

  window.__crmEdit = id => {
    const c = state.customers.find(x => x.id === id);
    if (c) openEdit(c);
  };
  window.__crmDel = id => {
    const c = state.customers.find(x => x.id === id);
    if (!c) return;
    deleteId = id;
    document.getElementById('crm-del-text').textContent = `Permanently delete ${c.name} (${c.id})?`;
    document.getElementById('crm-del-modal').classList.add('open');
  };

  document.getElementById('crm-search').addEventListener('input', () => { page = 1; render(); });
  document.getElementById('crm-status-filter').addEventListener('change', () => { page = 1; render(); });
  document.getElementById('crm-tier-filter').addEventListener('change', () => { page = 1; render(); });
  document.getElementById('crm-prev-page').addEventListener('click', () => { if (page > 1) { page--; render(); } });
  document.getElementById('crm-next-page').addEventListener('click', () => { page++; render(); });
  document.querySelectorAll('th[data-sort]').forEach(th => {
    th.addEventListener('click', () => {
      const k = th.getAttribute('data-sort');
      if (sortKey === k) sortDir *= -1; else { sortKey = k; sortDir = 1; }
      render();
    });
  });
  document.getElementById('crm-new-btn').addEventListener('click', () => openEdit(null));
  document.getElementById('crm-modal-cancel').addEventListener('click', () => document.getElementById('crm-modal').classList.remove('open'));
  document.getElementById('crm-del-cancel').addEventListener('click', () => document.getElementById('crm-del-modal').classList.remove('open'));

  document.getElementById('crm-modal-save').addEventListener('click', async () => {
    if (window.__farm.shouldNoop()) { window.__farm.toast('Request ignored (simulated no-op).', 'warn'); return; }
    const name = document.getElementById('crm-f-name').value.trim();
    const email = document.getElementById('crm-f-email').value.trim();
    const company = document.getElementById('crm-f-company').value.trim();
    if (!name || !company || !email.includes('@')) {
      document.getElementById('crm-f-error').textContent = 'Name, valid email (@), and company are required.';
      return;
    }
    const payload = {
      name, email, company,
      tier: document.getElementById('crm-f-tier').value,
      status: document.getElementById('crm-f-status').value,
      mrr: Number(document.getElementById('crm-f-mrr').value || 0),
      owner: document.getElementById('crm-f-owner').value,
      notes: document.getElementById('crm-f-notes').value.trim(),
    };
    if (editId) {
      await window.__farm.api('/api/crm/customers/' + editId, 'PUT', payload);
      window.__farm.toast('Updated ' + editId, 'ok');
    } else {
      const r = await window.__farm.api('/api/crm/customers', 'POST', payload);
      window.__farm.toast('Created ' + r.customer.id, 'ok');
    }
    document.getElementById('crm-modal').classList.remove('open');
    await load();
  });

  document.getElementById('crm-del-confirm').addEventListener('click', async () => {
    if (!deleteId) return;
    await window.__farm.api('/api/crm/customers/' + deleteId, 'DELETE');
    window.__farm.toast('Deleted ' + deleteId, 'danger');
    deleteId = null;
    document.getElementById('crm-del-modal').classList.remove('open');
    await load();
  });

  load();
})();
"""
    return wrap_page("PulseCRM Admin Console", body, js, theme_name=theme_name, font_scale=font_scale)


def render_kanban_page(theme_name: str = "light", font_scale: float = 1.0) -> str:
    body = r"""
<div class="container">
  <div class="card" style="margin-bottom:12px;">
    <div class="row">
      <input id="kb-search" data-testid="kb-search" type="text" placeholder="Search tickets..." style="width:220px;">
      <select id="kb-priority-filter" data-testid="kb-priority-filter">
        <option value="">All Priorities</option>
        <option>Critical</option><option>High</option><option>Medium</option><option>Low</option>
      </select>
      <select id="kb-assignee-filter" data-testid="kb-assignee-filter">
        <option value="">All Assignees</option>
        <option>Sarah</option><option>Devon</option><option>Lin</option><option>Marco</option>
      </select>
      <div class="spacer"></div>
      <button id="kb-new-btn" data-testid="kb-new-btn" class="primary">+ New Ticket</button>
    </div>
  </div>
  <div id="kb-board" style="display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; align-items:start;"></div>
</div>

<div id="kb-modal" class="modal-backdrop" data-testid="kb-modal" role="dialog">
  <div class="modal" style="width:520px;">
    <h3 id="kb-modal-title">New Ticket</h3>
    <div class="field"><label>Title *</label><input id="kb-f-title" data-testid="kb-f-title" type="text"></div>
    <div class="row">
      <div class="field" style="flex:1;"><label>Status</label>
        <select id="kb-f-status" data-testid="kb-f-status"><option>Backlog</option><option>In Progress</option><option>Review</option><option>Done</option></select>
      </div>
      <div class="field" style="flex:1;"><label>Priority</label>
        <select id="kb-f-priority" data-testid="kb-f-priority"><option>Low</option><option>Medium</option><option>High</option><option>Critical</option></select>
      </div>
      <div class="field" style="flex:1;"><label>Assignee</label>
        <select id="kb-f-assignee" data-testid="kb-f-assignee"><option>Sarah</option><option>Devon</option><option>Lin</option><option>Marco</option></select>
      </div>
    </div>
    <div class="field"><label>Description</label><textarea id="kb-f-desc" data-testid="kb-f-desc" rows="3"></textarea></div>
    <div id="kb-comments-wrap" style="display:none; margin-top:8px;">
      <label class="muted"><strong>Comments</strong></label>
      <div id="kb-comments-list" style="max-height:110px; overflow-y:auto; margin:6px 0; display:flex; flex-direction:column; gap:4px;"></div>
      <div class="row">
        <input id="kb-comment-input" data-testid="kb-comment-input" type="text" placeholder="Add a comment..." style="flex:1;">
        <button id="kb-comment-btn" data-testid="kb-comment-btn">Post Comment</button>
      </div>
    </div>
    <div id="kb-f-error" class="error-text" data-testid="kb-f-error"></div>
    <div class="row" style="justify-content:space-between; margin-top:10px;">
      <button id="kb-del-btn" data-testid="kb-del-btn" class="danger" style="display:none;">Delete Ticket</button>
      <div class="spacer"></div>
      <button id="kb-modal-cancel" data-testid="kb-modal-cancel">Cancel</button>
      <button id="kb-modal-save" data-testid="kb-modal-save" class="primary">Save Ticket</button>
    </div>
  </div>
</div>
"""
    js = r"""
(function() {
  const COLS = ['Backlog', 'In Progress', 'Review', 'Done'];
  let state = { tickets: [] };
  let activeId = null;

  function prioBadge(p) {
    const cls = p === 'Critical' ? 'danger' : (p === 'High' ? 'warn' : (p === 'Low' ? '' : 'info'));
    return `<span class="badge ${cls}">${p}</span>`;
  }

  function render() {
    const q = document.getElementById('kb-search').value.trim().toLowerCase();
    const pf = document.getElementById('kb-priority-filter').value;
    const af = document.getElementById('kb-assignee-filter').value;
    const board = document.getElementById('kb-board');
    board.innerHTML = COLS.map(col => {
      const items = state.tickets.filter(t => {
        if (t.status !== col) return false;
        if (pf && t.priority !== pf) return false;
        if (af && t.assignee !== af) return false;
        if (q && !(t.id + ' ' + t.title + ' ' + t.description).toLowerCase().includes(q)) return false;
        return true;
      });
      const cards = items.map(t => `
        <div class="card" data-testid="kb-card-${t.id}" style="margin-bottom:8px; padding:10px; cursor:pointer;" onclick="window.__kbOpen('${t.id}')">
          <div class="row" style="justify-content:space-between; margin-bottom:4px;">
            <span class="muted"><strong>${t.id}</strong></span>
            ${prioBadge(t.priority)}
          </div>
          <div style="font-weight:600; margin-bottom:6px;">${t.title}</div>
          <div class="row" style="justify-content:space-between;">
            <span class="badge">${t.assignee}</span>
            <span class="muted">${(t.comments || []).length} cmt</span>
          </div>
        </div>`).join('');
      return `
        <div class="card" data-testid="kb-col-${col.replace(/\s+/g,'-').toLowerCase()}" style="background:var(--surface2);">
          <div class="row" style="justify-content:space-between; margin-bottom:8px;">
            <strong>${col}</strong><span class="badge">${items.length}</span>
          </div>
          ${cards || '<div class="muted">Empty</div>'}
        </div>`;
    }).join('');
  }

  async function load() {
    state = await window.__farm.api('/api/kanban/tickets');
    render();
  }

  function openModal(t) {
    activeId = t ? t.id : null;
    document.getElementById('kb-modal-title').textContent = t ? ('Edit ' + t.id) : 'New Ticket';
    document.getElementById('kb-f-title').value = t ? t.title : '';
    document.getElementById('kb-f-status').value = t ? t.status : 'Backlog';
    document.getElementById('kb-f-priority').value = t ? t.priority : 'Medium';
    document.getElementById('kb-f-assignee').value = t ? t.assignee : 'Sarah';
    document.getElementById('kb-f-desc').value = t ? (t.description || '') : '';
    document.getElementById('kb-f-error').textContent = '';
    document.getElementById('kb-del-btn').style.display = t ? 'inline-block' : 'none';
    document.getElementById('kb-comments-wrap').style.display = t ? 'block' : 'none';
    document.getElementById('kb-comment-input').value = '';
    if (t) {
      document.getElementById('kb-comments-list').innerHTML = (t.comments || []).map(c =>
        `<div class="card" style="padding:6px 8px; font-size:0.85em;"><strong>${c.author}:</strong> ${c.text}</div>`
      ).join('') || '<div class="muted">No comments yet.</div>';
    }
    document.getElementById('kb-modal').classList.add('open');
  }

  window.__kbOpen = id => {
    const t = state.tickets.find(x => x.id === id);
    if (t) openModal(t);
  };

  document.getElementById('kb-search').addEventListener('input', render);
  document.getElementById('kb-priority-filter').addEventListener('change', render);
  document.getElementById('kb-assignee-filter').addEventListener('change', render);
  document.getElementById('kb-new-btn').addEventListener('click', () => openModal(null));
  document.getElementById('kb-modal-cancel').addEventListener('click', () => document.getElementById('kb-modal').classList.remove('open'));

  document.getElementById('kb-modal-save').addEventListener('click', async () => {
    const title = document.getElementById('kb-f-title').value.trim();
    if (!title) { document.getElementById('kb-f-error').textContent = 'Title is required.'; return; }
    const payload = {
      title,
      status: document.getElementById('kb-f-status').value,
      priority: document.getElementById('kb-f-priority').value,
      assignee: document.getElementById('kb-f-assignee').value,
      description: document.getElementById('kb-f-desc').value.trim(),
    };
    if (activeId) {
      await window.__farm.api('/api/kanban/tickets/' + activeId, 'PUT', payload);
      window.__farm.toast('Saved ' + activeId, 'ok');
    } else {
      const r = await window.__farm.api('/api/kanban/tickets', 'POST', payload);
      window.__farm.toast('Created ' + r.ticket.id, 'ok');
    }
    document.getElementById('kb-modal').classList.remove('open');
    await load();
  });

  document.getElementById('kb-comment-btn').addEventListener('click', async () => {
    if (!activeId) return;
    const text = document.getElementById('kb-comment-input').value.trim();
    if (!text) return;
    const r = await window.__farm.api('/api/kanban/tickets/' + activeId + '/comments', 'POST', { author: 'Agent', text });
    window.__farm.toast('Comment posted', 'ok');
    await load();
    openModal(r.ticket);
  });

  document.getElementById('kb-del-btn').addEventListener('click', async () => {
    if (!activeId) return;
    await window.__farm.api('/api/kanban/tickets/' + activeId, 'DELETE');
    window.__farm.toast('Deleted ' + activeId, 'danger');
    activeId = null;
    document.getElementById('kb-modal').classList.remove('open');
    await load();
  });

  load();
})();
"""
    return wrap_page("ShipBoard Issue Tracker", body, js, theme_name=theme_name, font_scale=font_scale)


def render_workspace_page(theme_name: str = "light", font_scale: float = 1.0) -> str:
    body = r"""
<div class="container" style="display:grid; grid-template-columns:190px 1fr; gap:12px;">
  <div class="card" style="display:flex; flex-direction:column; gap:6px;">
    <button id="ws-compose-btn" data-testid="ws-compose-btn" class="primary">+ Compose Mail</button>
    <button id="ws-new-event-btn" data-testid="ws-new-event-btn">+ New Event</button>
    <hr style="width:100%; border:none; border-top:1px solid var(--border); margin:6px 0;">
    <button data-folder="Inbox" data-testid="ws-folder-inbox">Inbox</button>
    <button data-folder="Sent" data-testid="ws-folder-sent">Sent</button>
    <button data-folder="Drafts" data-testid="ws-folder-drafts">Drafts</button>
    <button data-folder="Archive" data-testid="ws-folder-archive">Archive</button>
    <button data-folder="Trash" data-testid="ws-folder-trash">Trash</button>
    <hr style="width:100%; border:none; border-top:1px solid var(--border); margin:6px 0;">
    <button id="ws-tab-calendar" data-testid="ws-tab-calendar">Calendar</button>
  </div>
  <div>
    <div id="ws-mail-view" class="card">
      <div class="row" style="margin-bottom:8px;">
        <h3 id="ws-folder-title" style="margin:0;">Inbox</h3>
        <div class="spacer"></div>
        <input id="ws-search" data-testid="ws-search" type="text" placeholder="Search mail..." style="width:220px;">
      </div>
      <table>
        <thead><tr><th>From</th><th>Subject</th><th>Date</th><th>Actions</th></tr></thead>
        <tbody id="ws-mail-tbody"></tbody>
      </table>
      <div id="ws-mail-detail" class="card" style="margin-top:10px; display:none; background:var(--surface2);"></div>
    </div>
    <div id="ws-cal-view" class="card" style="display:none;">
      <div class="row" style="margin-bottom:8px;">
        <h3 style="margin:0;">Calendar Schedule</h3>
        <div class="spacer"></div>
      </div>
      <table>
        <thead><tr><th>Date</th><th>Time</th><th>Event</th><th>Duration</th><th>Location</th><th>Actions</th></tr></thead>
        <tbody id="ws-cal-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<div id="ws-compose-modal" class="modal-backdrop" data-testid="ws-compose-modal" role="dialog">
  <div class="modal">
    <h3>Compose Email</h3>
    <div class="field"><label>To *</label><input id="ws-c-to" data-testid="ws-c-to" type="email" placeholder="name@example.local"></div>
    <div class="field"><label>Subject *</label><input id="ws-c-subject" data-testid="ws-c-subject" type="text"></div>
    <div class="field"><label>Body</label><textarea id="ws-c-body" data-testid="ws-c-body" rows="4"></textarea></div>
    <div id="ws-c-error" class="error-text" data-testid="ws-c-error"></div>
    <div class="row" style="justify-content:flex-end;">
      <button id="ws-c-cancel" data-testid="ws-c-cancel">Cancel</button>
      <button id="ws-c-send" data-testid="ws-c-send" class="primary">Send Email</button>
    </div>
  </div>
</div>

<div id="ws-event-modal" class="modal-backdrop" data-testid="ws-event-modal" role="dialog">
  <div class="modal">
    <h3>Create Calendar Event</h3>
    <div class="field"><label>Title *</label><input id="ws-e-title" data-testid="ws-e-title" type="text"></div>
    <div class="row">
      <div class="field" style="flex:1;"><label>Date *</label><input id="ws-e-date" data-testid="ws-e-date" type="date" value="2026-12-23"></div>
      <div class="field" style="flex:1;"><label>Time *</label><input id="ws-e-time" data-testid="ws-e-time" type="time" value="15:00"></div>
    </div>
    <div class="row">
      <div class="field" style="flex:1;"><label>Duration</label><input id="ws-e-dur" data-testid="ws-e-dur" type="text" value="30m"></div>
      <div class="field" style="flex:1;"><label>Location</label><input id="ws-e-loc" data-testid="ws-e-loc" type="text" value="Room C"></div>
    </div>
    <div id="ws-e-error" class="error-text" data-testid="ws-e-error"></div>
    <div class="row" style="justify-content:flex-end;">
      <button id="ws-e-cancel" data-testid="ws-e-cancel">Cancel</button>
      <button id="ws-e-save" data-testid="ws-e-save" class="primary">Create Event</button>
    </div>
  </div>
</div>
"""
    js = r"""
(function() {
  let state = { emails: [], events: [] };
  let folder = 'Inbox';
  let view = 'mail';
  let selectedEmailId = null;

  function render() {
    document.getElementById('ws-mail-view').style.display = view === 'mail' ? 'block' : 'none';
    document.getElementById('ws-cal-view').style.display = view === 'cal' ? 'block' : 'none';
    document.getElementById('ws-folder-title').textContent = folder;
    const q = document.getElementById('ws-search').value.trim().toLowerCase();
    const list = state.emails.filter(e => e.folder === folder && (!q || (e.subject + ' ' + e.from + ' ' + e.body).toLowerCase().includes(q)));
    document.getElementById('ws-mail-tbody').innerHTML = list.map(e => `
      <tr data-testid="ws-email-${e.id}">
        <td>${e.unread ? '<strong>' : ''}${e.from}${e.unread ? '</strong>' : ''}</td>
        <td><a href="#" data-testid="ws-open-${e.id}" onclick="window.__wsOpen('${e.id}');return false;">${e.starred ? '★ ' : ''}${e.subject}</a></td>
        <td class="muted">${e.date}</td>
        <td>
          <button class="sm" data-testid="ws-star-${e.id}" onclick="window.__wsStar('${e.id}')">${e.starred ? 'Unstar' : 'Star'}</button>
          <button class="sm" data-testid="ws-archive-${e.id}" onclick="window.__wsMove('${e.id}','Archive')">Archive</button>
          <button class="sm danger" data-testid="ws-trash-${e.id}" onclick="window.__wsMove('${e.id}','Trash')">Delete</button>
        </td>
      </tr>`).join('') || '<tr><td colspan="4" class="muted">No messages in ' + folder + '.</td></tr>';

    const det = document.getElementById('ws-mail-detail');
    const sel = state.emails.find(e => e.id === selectedEmailId);
    if (sel && view === 'mail') {
      det.style.display = 'block';
      det.innerHTML = `<div class="row" style="justify-content:space-between;"><strong>${sel.subject}</strong><span class="muted">${sel.from} -> ${sel.to}</span></div><p>${sel.body}</p>`;
    } else det.style.display = 'none';

    document.getElementById('ws-cal-tbody').innerHTML = state.events.map(ev => `
      <tr data-testid="ws-ev-${ev.id}">
        <td>${ev.date}</td><td>${ev.time}</td><td><strong>${ev.title}</strong></td><td>${ev.duration}</td><td>${ev.location}</td>
        <td><button class="sm danger" data-testid="ws-ev-del-${ev.id}" onclick="window.__wsDelEv('${ev.id}')">Remove</button></td>
      </tr>`).join('') || '<tr><td colspan="6" class="muted">No events scheduled.</td></tr>';
  }

  async function load() {
    state = await window.__farm.api('/api/workspace/data');
    render();
  }

  window.__wsOpen = async id => {
    selectedEmailId = id;
    await window.__farm.api('/api/workspace/emails/' + id, 'PUT', { unread: false });
    await load();
  };
  window.__wsStar = async id => {
    const e = state.emails.find(x => x.id === id);
    if (!e) return;
    await window.__farm.api('/api/workspace/emails/' + id, 'PUT', { starred: !e.starred });
    await load();
  };
  window.__wsMove = async (id, dest) => {
    await window.__farm.api('/api/workspace/emails/' + id, 'PUT', { folder: dest });
    window.__farm.toast('Moved ' + id + ' to ' + dest, 'ok');
    if (selectedEmailId === id) selectedEmailId = null;
    await load();
  };
  window.__wsDelEv = async id => {
    await window.__farm.api('/api/workspace/events/' + id, 'DELETE');
    window.__farm.toast('Removed event ' + id, 'danger');
    await load();
  };

  document.querySelectorAll('button[data-folder]').forEach(btn => {
    btn.addEventListener('click', () => { view = 'mail'; folder = btn.getAttribute('data-folder'); selectedEmailId = null; render(); });
  });
  document.getElementById('ws-tab-calendar').addEventListener('click', () => { view = 'cal'; render(); });
  document.getElementById('ws-search').addEventListener('input', render);
  document.getElementById('ws-compose-btn').addEventListener('click', () => {
    document.getElementById('ws-c-to').value = '';
    document.getElementById('ws-c-subject').value = '';
    document.getElementById('ws-c-body').value = '';
    document.getElementById('ws-c-error').textContent = '';
    document.getElementById('ws-compose-modal').classList.add('open');
  });
  document.getElementById('ws-c-cancel').addEventListener('click', () => document.getElementById('ws-compose-modal').classList.remove('open'));
  document.getElementById('ws-c-send').addEventListener('click', async () => {
    const to = document.getElementById('ws-c-to').value.trim();
    const subject = document.getElementById('ws-c-subject').value.trim();
    const body = document.getElementById('ws-c-body').value.trim();
    if (!to.includes('@') || !subject) { document.getElementById('ws-c-error').textContent = 'Valid recipient email and subject required.'; return; }
    await window.__farm.api('/api/workspace/emails/send', 'POST', { to, subject, body });
    document.getElementById('ws-compose-modal').classList.remove('open');
    window.__farm.toast('Email sent to ' + to, 'ok');
    await load();
  });

  document.getElementById('ws-new-event-btn').addEventListener('click', () => {
    document.getElementById('ws-e-title').value = '';
    document.getElementById('ws-e-error').textContent = '';
    document.getElementById('ws-event-modal').classList.add('open');
  });
  document.getElementById('ws-e-cancel').addEventListener('click', () => document.getElementById('ws-event-modal').classList.remove('open'));
  document.getElementById('ws-e-save').addEventListener('click', async () => {
    const title = document.getElementById('ws-e-title').value.trim();
    const date = document.getElementById('ws-e-date').value;
    const time = document.getElementById('ws-e-time').value;
    if (!title || !date || !time) { document.getElementById('ws-e-error').textContent = 'Title, date, and time are required.'; return; }
    await window.__farm.api('/api/workspace/events', 'POST', {
      title, date, time,
      duration: document.getElementById('ws-e-dur').value.trim() || '30m',
      location: document.getElementById('ws-e-loc').value.trim() || 'TBD',
    });
    document.getElementById('ws-event-modal').classList.remove('open');
    view = 'cal';
    window.__farm.toast('Event created: ' + title, 'ok');
    await load();
  });

  load();
})();
"""
    return wrap_page("DeskFlow Mail & Calendar", body, js, theme_name=theme_name, font_scale=font_scale)


def render_commerce_docs_page(theme_name: str = "light", font_scale: float = 1.0) -> str:
    body = r"""
<div class="container">
  <div class="row" style="margin-bottom:10px;">
    <button id="cd-tab-store" data-testid="cd-tab-store" class="primary">Store Catalog</button>
    <button id="cd-tab-docs" data-testid="cd-tab-docs">Docs & Spreadsheet</button>
    <div class="spacer"></div>
    <button id="cd-cart-btn" data-testid="cd-cart-btn">Cart (<span id="cd-cart-count">0</span>)</button>
  </div>

  <div id="cd-store-view" class="card">
    <div class="row" style="margin-bottom:10px;">
      <input id="cd-search" data-testid="cd-search" type="text" placeholder="Search products..." style="width:220px;">
      <select id="cd-cat-filter" data-testid="cd-cat-filter">
        <option value="">All Categories</option>
        <option>Hardware</option><option>Audio</option><option>Display</option><option>Lighting</option>
      </select>
    </div>
    <div id="cd-product-grid" style="display:grid; grid-template-columns:repeat(4, 1fr); gap:10px;"></div>
    <div class="card" style="margin-top:12px; background:var(--surface2);">
      <strong>Recent Orders:</strong> <span id="cd-orders-summary" class="muted">None yet.</span>
    </div>
  </div>

  <div id="cd-docs-view" style="display:none; grid-template-columns:1fr 1fr; gap:12px;">
    <div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:6px;">
        <strong>Inline Document</strong>
        <span class="badge ok" id="cd-autosave-badge" data-testid="cd-autosave-badge">Saved</span>
      </div>
      <div class="field"><label>Title</label><input id="cd-doc-title" data-testid="cd-doc-title" type="text"></div>
      <div class="field"><label>Body (autosaves)</label><textarea id="cd-doc-body" data-testid="cd-doc-body" rows="7"></textarea></div>
      <button id="cd-doc-save-btn" data-testid="cd-doc-save-btn" class="primary">Save Document</button>
    </div>
    <div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:8px;">
        <strong>Budget Spreadsheet</strong>
        <span class="badge info">Total: $<span id="cd-sheet-total">0</span></span>
      </div>
      <table>
        <thead><tr><th>Item</th><th>Qty</th><th>Unit ($)</th><th>Line Total</th></tr></thead>
        <tbody id="cd-sheet-tbody"></tbody>
      </table>
      <div class="row" style="margin-top:8px;">
        <input id="cd-row-item" data-testid="cd-row-item" type="text" placeholder="Item" style="width:120px;">
        <input id="cd-row-qty" data-testid="cd-row-qty" type="number" min="1" value="1" style="width:70px;">
        <input id="cd-row-price" data-testid="cd-row-price" type="number" min="0" value="100" style="width:90px;">
        <button id="cd-row-add" data-testid="cd-row-add" class="primary sm">Add Row</button>
      </div>
    </div>
  </div>
</div>

<div id="cd-cart-modal" class="modal-backdrop" data-testid="cd-cart-modal" role="dialog">
  <div class="modal">
    <h3>Shopping Cart & Checkout</h3>
    <div id="cd-cart-items" style="margin-bottom:10px;"></div>
    <div class="row" style="justify-content:space-between; margin-bottom:10px;">
      <strong>Total: $<span id="cd-cart-total">0</span></strong>
    </div>
    <div class="field"><label>Shipping Address *</label><input id="cd-ship-addr" data-testid="cd-ship-addr" type="text" placeholder="123 Main St"></div>
    <div id="cd-cart-error" class="error-text" data-testid="cd-cart-error"></div>
    <div class="row" style="justify-content:flex-end;">
      <button id="cd-cart-close" data-testid="cd-cart-close">Close</button>
      <button id="cd-checkout-btn" data-testid="cd-checkout-btn" class="primary">Place Order</button>
    </div>
  </div>
</div>
"""
    js = r"""
(function() {
  let state = { products: [], cart: [], orders: [], sheet_rows: [], doc_title: '', doc_body: '' };
  let tab = 'store';
  let saveTimer = null;

  function render() {
    document.getElementById('cd-store-view').style.display = tab === 'store' ? 'block' : 'none';
    document.getElementById('cd-docs-view').style.display = tab === 'docs' ? 'grid' : 'none';
    document.getElementById('cd-cart-count').textContent = state.cart.reduce((a, x) => a + x.qty, 0);

    const q = document.getElementById('cd-search').value.trim().toLowerCase();
    const cf = document.getElementById('cd-cat-filter').value;
    const prods = state.products.filter(p => (!cf || p.category === cf) && (!q || (p.name + ' ' + p.category).toLowerCase().includes(q)));
    document.getElementById('cd-product-grid').innerHTML = prods.map(p => `
      <div class="card" data-testid="cd-prod-${p.id}">
        <span class="badge">${p.category}</span>
        <div style="font-weight:600; margin:6px 0 4px 0;">${p.name}</div>
        <div class="row" style="justify-content:space-between;">
          <strong>$${p.price}</strong><span class="muted">Stock: ${p.stock}</span>
        </div>
        <button class="primary sm" style="width:100%; margin-top:8px;" data-testid="cd-add-${p.id}" onclick="window.__cdAdd('${p.id}')">Add to Cart</button>
      </div>`).join('');

    document.getElementById('cd-orders-summary').textContent = state.orders.length
      ? state.orders.map(o => `${o.id} ($${o.total})`).join(', ')
      : 'None yet.';

    let total = 0;
    document.getElementById('cd-sheet-tbody').innerHTML = state.sheet_rows.map(r => {
      const lt = r.qty * r.unit_price;
      total += lt;
      return `<tr><td>${r.item}</td><td>${r.qty}</td><td>$${r.unit_price}</td><td>$${lt}</td></tr>`;
    }).join('');
    document.getElementById('cd-sheet-total').textContent = total.toLocaleString();
  }

  async function load() {
    state = await window.__farm.api('/api/commerce/data');
    if (document.activeElement !== document.getElementById('cd-doc-title')) {
      document.getElementById('cd-doc-title').value = state.doc_title || '';
    }
    if (document.activeElement !== document.getElementById('cd-doc-body')) {
      document.getElementById('cd-doc-body').value = state.doc_body || '';
    }
    render();
  }

  window.__cdAdd = async pid => {
    await window.__farm.api('/api/commerce/cart', 'POST', { product_id: pid, qty: 1 });
    window.__farm.toast('Added ' + pid + ' to cart', 'ok');
    await load();
  };

  function openCart() {
    let total = 0;
    const html = state.cart.map(c => {
      const p = state.products.find(x => x.id === c.product_id) || { name: c.product_id, price: 0 };
      const sub = p.price * c.qty;
      total += sub;
      return `<div class="row" style="justify-content:space-between; margin-bottom:4px;"><span>${p.name} x${c.qty}</span><strong>$${sub}</strong></div>`;
    }).join('') || '<div class="muted">Cart is empty.</div>';
    document.getElementById('cd-cart-items').innerHTML = html;
    document.getElementById('cd-cart-total').textContent = total;
    document.getElementById('cd-cart-error').textContent = '';
    document.getElementById('cd-cart-modal').classList.add('open');
  }

  async function saveDoc() {
    document.getElementById('cd-autosave-badge').textContent = 'Saving...';
    await window.__farm.api('/api/commerce/doc', 'PUT', {
      title: document.getElementById('cd-doc-title').value,
      body: document.getElementById('cd-doc-body').value,
    });
    document.getElementById('cd-autosave-badge').textContent = 'Saved';
    await load();
  }

  document.getElementById('cd-tab-store').addEventListener('click', () => { tab = 'store'; render(); });
  document.getElementById('cd-tab-docs').addEventListener('click', () => { tab = 'docs'; render(); });
  document.getElementById('cd-search').addEventListener('input', render);
  document.getElementById('cd-cat-filter').addEventListener('change', render);
  document.getElementById('cd-cart-btn').addEventListener('click', openCart);
  document.getElementById('cd-cart-close').addEventListener('click', () => document.getElementById('cd-cart-modal').classList.remove('open'));
  document.getElementById('cd-checkout-btn').addEventListener('click', async () => {
    const addr = document.getElementById('cd-ship-addr').value.trim();
    if (!state.cart.length) { document.getElementById('cd-cart-error').textContent = 'Cart is empty.'; return; }
    if (!addr) { document.getElementById('cd-cart-error').textContent = 'Shipping address required.'; return; }
    const r = await window.__farm.api('/api/commerce/orders', 'POST', { shipping_address: addr });
    document.getElementById('cd-cart-modal').classList.remove('open');
    window.__farm.toast('Order placed: ' + r.order.id, 'ok');
    await load();
  });

  document.getElementById('cd-doc-save-btn').addEventListener('click', saveDoc);
  ['cd-doc-title', 'cd-doc-body'].forEach(id => {
    document.getElementById(id).addEventListener('input', () => {
      document.getElementById('cd-autosave-badge').textContent = 'Editing...';
      if (saveTimer) clearTimeout(saveTimer);
      saveTimer = setTimeout(saveDoc, 650);
    });
  });

  document.getElementById('cd-row-add').addEventListener('click', async () => {
    const item = document.getElementById('cd-row-item').value.trim();
    if (!item) return;
    await window.__farm.api('/api/commerce/sheet', 'POST', {
      item,
      qty: Number(document.getElementById('cd-row-qty').value || 1),
      unit_price: Number(document.getElementById('cd-row-price').value || 0),
    });
    document.getElementById('cd-row-item').value = '';
    window.__farm.toast('Row added: ' + item, 'ok');
    await load();
  });

  load();
})();
"""
    return wrap_page("MarketGrid Store & Docs", body, js, theme_name=theme_name, font_scale=font_scale)
