"""App registry, theme presets, S3 modal templates (train vs eval holdout), and seeded state generators."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AppSpec:
    app_id: str
    title: str
    eval_only: bool
    description: str
    non_idempotent_actions: tuple[str, ...]


@dataclass(frozen=True)
class S3ModalTemplate:
    template_id: str
    eval_only: bool
    severity: str  # "warning" | "error" | "info" | "confirm"
    title: str
    body: str
    primary_label: str
    secondary_label: str
    accent_color: str


APP_SPECS: dict[str, AppSpec] = {
    "crm": AppSpec(
        app_id="crm",
        title="PulseCRM Admin Console",
        eval_only=False,
        description="Paginated accounts table, search/filters, sorting, form modal validation, destructive delete confirmation, loading spinners.",
        non_idempotent_actions=("delete_customer", "create_customer"),
    ),
    "kanban": AppSpec(
        app_id="kanban",
        title="ShipBoard Issue Tracker",
        eval_only=False,
        description="Issue tracker & Kanban board with status columns, create/edit/assign tickets, comments, filters, async saves.",
        non_idempotent_actions=("create_ticket", "add_comment", "delete_ticket"),
    ),
    "workspace": AppSpec(
        app_id="workspace",
        title="DeskFlow Mail & Calendar",
        eval_only=False,
        description="Webmail inbox/folders, non-idempotent compose/send emails, calendar event creation, toast alerts.",
        non_idempotent_actions=("send_email", "delete_email", "create_event"),
    ),
    "commerce_docs": AppSpec(
        app_id="commerce_docs",
        title="MarketGrid Store & Docs",
        eval_only=False,
        description="Product catalog, cart, non-idempotent checkout + inline editable doc/spreadsheet with 530ms blinking cursor & autosave.",
        non_idempotent_actions=("place_order",),
    ),
    "file_manager": AppSpec(
        app_id="file_manager",
        title="LocalVault File Manager",
        eval_only=True,
        description="STRICTLY HELD-OUT EVAL APP: Virtual filesystem browser, folder ops, rename, move, delete confirmation, preview panel.",
        non_idempotent_actions=("delete_file", "create_folder"),
    ),
    "code_review": AppSpec(
        app_id="code_review",
        title="PatchDock PR Review IDE",
        eval_only=True,
        description="STRICTLY HELD-OUT EVAL APP: Pull requests, diff viewer, inline comments, approve/request-changes/merge.",
        non_idempotent_actions=("merge_pr", "add_review_comment"),
    ),
}

TRAIN_APPS: tuple[str, ...] = tuple(k for k, v in APP_SPECS.items() if not v.eval_only)
EVAL_ONLY_APPS: tuple[str, ...] = tuple(k for k, v in APP_SPECS.items() if v.eval_only)


def get_app_spec(app_id: str) -> AppSpec:
    if app_id not in APP_SPECS:
        raise ValueError(f"Unknown app_id={app_id!r}. Valid: {sorted(APP_SPECS)}")
    return APP_SPECS[app_id]


THEME_PRESETS: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#f4f6f9",
        "surface": "#ffffff",
        "surface2": "#eef2f6",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#59636e",
        "accent": "#0969da",
        "accent_hover": "#0550ae",
        "danger": "#cf222e",
        "ok": "#1a7f37",
        "warn": "#9a6700",
        "warn_bg": "#fff8c5",
    },
    "dark": {
        "bg": "#0d1117",
        "surface": "#161b22",
        "surface2": "#21262d",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "accent": "#2f81f7",
        "accent_hover": "#58a6ff",
        "danger": "#f85149",
        "ok": "#3fb950",
        "warn": "#d29922",
        "warn_bg": "#3b2f0b",
    },
    "slate": {
        "bg": "#edf2f7",
        "surface": "#ffffff",
        "surface2": "#e2e8f0",
        "border": "#cbd5e1",
        "text": "#0f172a",
        "muted": "#475569",
        "accent": "#0f766e",
        "accent_hover": "#115e59",
        "danger": "#dc2626",
        "ok": "#15803d",
        "warn": "#b45309",
        "warn_bg": "#fef3c7",
    },
    "warm": {
        "bg": "#faf6f0",
        "surface": "#fffdf9",
        "surface2": "#f2ebe0",
        "border": "#dfd3c3",
        "text": "#2c2520",
        "muted": "#6e6259",
        "accent": "#c2410c",
        "accent_hover": "#9a3412",
        "danger": "#b91c1c",
        "ok": "#15803d",
        "warn": "#a16207",
        "warn_bg": "#fef9c3",
    },
    "compact": {
        "bg": "#f1f5f9",
        "surface": "#ffffff",
        "surface2": "#e2e8f0",
        "border": "#cbd5e1",
        "text": "#1e293b",
        "muted": "#64748b",
        "accent": "#4f46e5",
        "accent_hover": "#4338ca",
        "danger": "#e11d48",
        "ok": "#059669",
        "warn": "#d97706",
        "warn_bg": "#fef3c7",
    },
}

# 12 diverse independent training modal templates for S3 interruption oversampling.
TRAIN_MODAL_TEMPLATES: tuple[S3ModalTemplate, ...] = (
    S3ModalTemplate("session_timeout", False, "warning", "Session Expiring Soon", "Your session expires in 2 minutes. Stay signed in to keep unsaved edits.", "Stay Signed In", "Dismiss", "#d97706"),
    S3ModalTemplate("sync_conflict", False, "error", "Merge Conflict Detected", "A newer revision was saved by another collaborator. Keep local changes or reload?", "Reload Latest", "Keep Local", "#dc2626"),
    S3ModalTemplate("quota_warning", False, "warning", "Storage Quota at 92%", "Workspace storage is nearly full. Archive old attachments or dismiss for now.", "Dismiss", "Manage Storage", "#ca8a04"),
    S3ModalTemplate("policy_ack", False, "info", "Updated Export Policy", "CSV exports now require workspace confirmation before download.", "Acknowledge", "Close", "#2563eb"),
    S3ModalTemplate("rate_limit_notice", False, "warning", "API Throttling Active", "Background requests are temporarily delayed due to high traffic.", "Understood", "Retry Now", "#ea580c"),
    S3ModalTemplate("draft_recovered", False, "info", "Recovered Unsaved Draft", "An autosaved draft from 3 minutes ago was found. Dismiss to continue.", "Ignore Draft", "Restore", "#0284c7"),
    S3ModalTemplate("security_check", False, "confirm", "Verify Workspace Action", "Unusual navigation speed detected. Confirm you want to continue editing.", "Continue", "Cancel", "#7c3aed"),
    S3ModalTemplate("maintenance_banner", False, "warning", "Scheduled Maintenance", "Read-only maintenance begins in 15 minutes. Save critical work now.", "Got It", "Remind Later", "#b45309"),
    S3ModalTemplate("browser_compat", False, "info", "Keyboard Shortcut Changed", "Use Ctrl+Enter to submit forms quickly in this workspace version.", "Close Notice", "Learn More", "#0f766e"),
    S3ModalTemplate("permission_prompt", False, "confirm", "Temporary Read Token", "Enabling preview shares a read-only link inside your organization.", "Deny", "Allow", "#4f46e5"),
    S3ModalTemplate("backup_complete", False, "info", "Snapshot Backup Ready", "Daily snapshot completed with 0 errors. Close this alert to proceed.", "Close", "View Log", "#16a34a"),
    S3ModalTemplate("network_reconnected", False, "warning", "Connection Interrupted", "Local cache resumed after a brief reconnect. Verify recent edits.", "Dismiss", "Refresh", "#e11d48"),
)

# 4 strictly held-out S3 modal templates ONLY for evaluating unseen-template recall!
EVAL_MODAL_TEMPLATES: tuple[S3ModalTemplate, ...] = (
    S3ModalTemplate("eval_license_renewal", True, "warning", "License Seat Limit Reached", "All team seats are currently assigned. Close to continue in read-write fallback.", "Continue Anyway", "Close", "#be123c"),
    S3ModalTemplate("eval_audit_freeze", True, "error", "Compliance Hold Activated", "Bulk deletion is temporarily restricted during quarterly audit window.", "Acknowledge", "Dismiss", "#9f1239"),
    S3ModalTemplate("eval_two_factor", True, "confirm", "Two-Factor Reminder", "Hardware key registration is recommended for administrator accounts.", "Remind Tomorrow", "Skip", "#6d28d9"),
    S3ModalTemplate("eval_region_switch", True, "info", "Latency Failover Active", "Traffic moved to backup local node with identical workspace state.", "Proceed", "Dismiss", "#0369a1"),
)

_FIRST_NAMES = ["Alice", "Ben", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Iris", "Jack", "Kate", "Liam", "Maya", "Noah", "Olivia", "Paul"]
_LAST_NAMES = ["Chen", "Patel", "Kim", "Lopez", "Smith", "Wang", "Brown", "Davis", "Miller", "Wilson", "Taylor", "Anderson", "Thomas", "Moore", "Martin", "Lee"]
_COMPANIES = ["Northstar Labs", "PeakFlow", "Cobalt Data", "HarborTech", "Redwood AI", "ClearMetric", "BlueRidge Ops", "Sunline Cloud", "VectorWorks", "GridPulse", "CedarSoft", "AmberCore"]
_TIERS = ["Enterprise", "Pro", "Starter"]
_CRM_STATUSES = ["Active", "Pending", "Inactive", "Churned"]


def _build_crm_state(rng: random.Random) -> dict[str, Any]:
    customers = []
    for i in range(1, 31):
        first = _FIRST_NAMES[(i - 1 + rng.randint(0, 5)) % len(_FIRST_NAMES)]
        last = _LAST_NAMES[(i * 3 + rng.randint(0, 4)) % len(_LAST_NAMES)]
        comp = _COMPANIES[(i + rng.randint(0, 3)) % len(_COMPANIES)]
        customers.append(
            {
                "id": f"CUST-{1000 + i}",
                "name": f"{first} {last}",
                "email": f"{first.lower()}.{last.lower()}{i}@example.local",
                "company": comp,
                "tier": _TIERS[rng.randint(0, len(_TIERS) - 1)],
                "status": _CRM_STATUSES[rng.randint(0, len(_CRM_STATUSES) - 1)],
                "mrr": rng.choice([49, 99, 299, 599, 1200, 2400, 4500]),
                "owner": rng.choice(["Sarah", "Devon", "Lin", "Marco"]),
                "notes": f"Account {i} onboarded via self-serve.",
            }
        )
    # Guarantee deterministic target records for reliable task templates
    customers[0].update({"id": "CUST-1001", "name": "Alice Chen", "company": "Northstar Labs", "tier": "Enterprise", "status": "Active", "mrr": 2400, "owner": "Sarah", "email": "alice.chen@example.local"})
    customers[1].update({"id": "CUST-1002", "name": "Ben Patel", "company": "PeakFlow", "tier": "Pro", "status": "Pending", "mrr": 599, "owner": "Devon", "email": "ben.patel@example.local"})
    customers[2].update({"id": "CUST-1003", "name": "Clara Kim", "company": "Cobalt Data", "tier": "Starter", "status": "Inactive", "mrr": 99, "owner": "Lin", "email": "clara.kim@example.local"})
    customers[3].update({"id": "CUST-1004", "name": "David Lopez", "company": "HarborTech", "tier": "Enterprise", "status": "Active", "mrr": 4500, "owner": "Marco", "email": "david.lopez@example.local"})
    customers[4].update({"id": "CUST-1005", "name": "Elena Smith", "company": "Redwood AI", "tier": "Pro", "status": "Churned", "mrr": 299, "owner": "Sarah", "email": "elena.smith@example.local"})
    customers[5].update({"id": "CUST-1006", "name": "Frank Wang", "company": "ClearMetric", "tier": "Starter", "status": "Pending", "mrr": 49, "owner": "Devon", "email": "frank.wang@example.local"})
    return {"customers": customers, "next_id": 1031, "deleted_ids": []}


def _build_kanban_state(rng: random.Random) -> dict[str, Any]:
    titles = [
        ("ISS-101", "Fix pagination offset on empty filter", "Backlog", "High", "Sarah", "backend"),
        ("ISS-102", "Add keyboard shortcut to quick search", "In Progress", "Medium", "Devon", "frontend"),
        ("ISS-103", "Audit export CSV quoting rules", "Review", "Low", "Lin", "backend"),
        ("ISS-104", "Upgrade local SQLite WAL checkpoint", "Done", "Medium", "Marco", "infra"),
        ("ISS-105", "Investigate modal focus trap bug", "Backlog", "Critical", "Sarah", "frontend"),
        ("ISS-106", "Reduce dashboard table redraw flicker", "In Progress", "High", "Devon", "frontend"),
        ("ISS-107", "Add retry banner for slow saves", "Review", "Medium", "Lin", "ux"),
        ("ISS-108", "Document webhook signature format", "Backlog", "Low", "Marco", "docs"),
        ("ISS-109", "Support dark theme contrast tokens", "In Progress", "Low", "Sarah", "ux"),
        ("ISS-110", "Cache weekly metrics aggregate query", "Done", "High", "Devon", "backend"),
        ("ISS-111", "Validate email domain on invite form", "Backlog", "Medium", "Lin", "security"),
        ("ISS-112", "Fix duplicate toast notification stack", "Review", "High", "Marco", "frontend"),
    ]
    tickets = []
    for tid, title, status, priority, assignee, label in titles:
        tickets.append(
            {
                "id": tid,
                "title": title,
                "status": status,
                "priority": priority,
                "assignee": assignee,
                "label": label,
                "description": f"Detailed tracking notes for {tid}: {title}.",
                "comments": [
                    {"author": assignee, "text": f"Picked up {tid} for sprint review.", "ts": "2026-12-18 09:30"}
                ]
                if rng.random() > 0.35 or tid in ("ISS-101", "ISS-102")
                else [],
            }
        )
    return {"tickets": tickets, "next_id": 113, "deleted_ids": []}


def _build_workspace_state(rng: random.Random) -> dict[str, Any]:
    emails = [
        {"id": "EM-1", "folder": "Inbox", "from": "ops@northstar.local", "to": "me@deskflow.local", "subject": "Q4 Launch Checklist", "body": "Please confirm the final launch timeline before Friday 5 PM.", "unread": True, "starred": True, "date": "09:15"},
        {"id": "EM-2", "folder": "Inbox", "from": "sarah@deskflow.local", "to": "me@deskflow.local", "subject": "Design Review Notes", "body": "Attached summary of spacing tweaks and table header alignment.", "unread": True, "starred": False, "date": "08:40"},
        {"id": "EM-3", "folder": "Inbox", "from": "billing@cloud.local", "to": "me@deskflow.local", "subject": "Monthly Invoice #4412", "body": "Your December invoice total is $1,240.00 due in 15 days.", "unread": False, "starred": False, "date": "Dec 18"},
        {"id": "EM-4", "folder": "Inbox", "from": "devon@deskflow.local", "to": "me@deskflow.local", "subject": "Release Blocker ISS-105", "body": "Focus trap reproduces when pressing Tab inside confirmation modal.", "unread": True, "starred": True, "date": "Dec 18"},
        {"id": "EM-5", "folder": "Inbox", "from": "hr@deskflow.local", "to": "me@deskflow.local", "subject": "Holiday Schedule Update", "body": "Office hours remain standard except Dec 25 and Jan 1.", "unread": False, "starred": False, "date": "Dec 17"},
        {"id": "EM-6", "folder": "Drafts", "from": "me@deskflow.local", "to": "lin@deskflow.local", "subject": "Sprint Capacity Draft", "body": "Drafting points allocation for next two weeks.", "unread": False, "starred": False, "date": "Dec 17"},
        {"id": "EM-7", "folder": "Sent", "from": "me@deskflow.local", "to": "marco@deskflow.local", "subject": "Re: CI Runtime", "body": "Looks good, please merge after green checks.", "unread": False, "starred": False, "date": "Dec 16"},
        {"id": "EM-8", "folder": "Archive", "from": "vendor@harbor.local", "to": "me@deskflow.local", "subject": "Contract Renewal Confirmed", "body": "Renewal signed through December 2027.", "unread": False, "starred": False, "date": "Dec 10"},
    ]
    events = [
        {"id": "EV-1", "title": "Daily Standup", "date": "2026-12-19", "time": "10:00", "duration": "30m", "attendees": "Team", "location": "Room A"},
        {"id": "EV-2", "title": "Design Critique", "date": "2026-12-19", "time": "14:00", "duration": "60m", "attendees": "Sarah, Devon", "location": "Room B"},
        {"id": "EV-3", "title": "Sprint Planning", "date": "2026-12-21", "time": "11:00", "duration": "90m", "attendees": "All Eng", "location": "Main Hall"},
        {"id": "EV-4", "title": "Vendor Sync", "date": "2026-12-22", "time": "15:30", "duration": "45m", "attendees": "Marco", "location": "Call 2"},
    ]
    _ = rng.random()  # consume rng deterministically
    return {"emails": emails, "events": events, "next_email_id": 9, "next_event_id": 5, "sent_log": []}


def _build_commerce_docs_state(rng: random.Random) -> dict[str, Any]:
    products = [
        {"id": "PRD-1", "name": "Mechanical Keyboard Pro", "category": "Hardware", "price": 149, "stock": 18, "rating": 4.8},
        {"id": "PRD-2", "name": "Ergonomic Laptop Stand", "category": "Hardware", "price": 69, "stock": 42, "rating": 4.6},
        {"id": "PRD-3", "name": "Noise-Cancel Headset", "category": "Audio", "price": 199, "stock": 12, "rating": 4.7},
        {"id": "PRD-4", "name": "USB-C 10-Port Dock", "category": "Hardware", "price": 119, "stock": 25, "rating": 4.5},
        {"id": "PRD-5", "name": "4K Studio Monitor", "category": "Display", "price": 499, "stock": 7, "rating": 4.9},
        {"id": "PRD-6", "name": "Desk Lamp LED Bar", "category": "Lighting", "price": 54, "stock": 31, "rating": 4.4},
        {"id": "PRD-7", "name": "Wireless Trackball Mouse", "category": "Hardware", "price": 89, "stock": 20, "rating": 4.5},
        {"id": "PRD-8", "name": "Compact Condenser Mic", "category": "Audio", "price": 129, "stock": 16, "rating": 4.6},
    ]
    sheet_rows = [
        {"id": "R1", "item": "Servers", "qty": 4, "unit_price": 1200},
        {"id": "R2", "item": "Monitors", "qty": 6, "unit_price": 499},
        {"id": "R3", "item": "Headsets", "qty": 8, "unit_price": 199},
        {"id": "R4", "item": "Docks", "qty": 5, "unit_price": 119},
    ]
    _ = rng.random()
    return {
        "products": products,
        "cart": [],
        "orders": [],
        "next_order_id": 5001,
        "doc_title": "Q4 Budget & Launch Notes",
        "doc_body": "Initial hardware procurement plan for Q4 expansion.\nReview monitor lead times before checkout.",
        "doc_saved_count": 0,
        "sheet_rows": sheet_rows,
        "next_row_id": 5,
    }


def _build_file_manager_state(rng: random.Random) -> dict[str, Any]:
    items = [
        {"id": "F-1", "name": "Documents", "path": "/", "kind": "folder", "size": 0, "modified": "2026-12-18"},
        {"id": "F-2", "name": "Reports", "path": "/", "kind": "folder", "size": 0, "modified": "2026-12-17"},
        {"id": "F-3", "name": "Archive", "path": "/", "kind": "folder", "size": 0, "modified": "2026-12-12"},
        {"id": "F-4", "name": "roadmap.md", "path": "/", "kind": "file", "size": 14, "modified": "2026-12-19", "content": "# 2027 Product Roadmap\n- Milestone A: Latency <35ms\n- Milestone B: Offline cache"},
        {"id": "F-5", "name": "budget_q4.csv", "path": "/", "kind": "file", "size": 28, "modified": "2026-12-18", "content": "dept,amount\neng,42000\nops,15000"},
        {"id": "F-6", "name": "notes.txt", "path": "/Documents", "kind": "file", "size": 6, "modified": "2026-12-16", "content": "Meeting notes from weekly sync."},
        {"id": "F-7", "name": "summary_dec.md", "path": "/Reports", "kind": "file", "size": 19, "modified": "2026-12-18", "content": "December KPI summary report."},
        {"id": "F-8", "name": "old_spec.txt", "path": "/Archive", "kind": "file", "size": 9, "modified": "2026-11-01", "content": "Deprecated specification draft."},
    ]
    _ = rng.random()
    return {"items": items, "next_id": 9, "deleted_ids": []}


def _build_code_review_state(rng: random.Random) -> dict[str, Any]:
    prs = [
        {
            "id": "PR-201",
            "title": "Add mod-4 pre-timestamp padding helper",
            "author": "alice",
            "branch": "feat/mod4-pad",
            "status": "Open",
            "ci": "Passing",
            "review_state": "Pending",
            "files": [
                {"path": "src/ticks.py", "diff": "+ def pad_len(l_before, l_ts):\n+     return (-(l_before + l_ts + 1)) % 4\n  def format_ts(sec):\n      return f'<{sec:.1f} seconds>'"},
            ],
            "comments": [{"author": "bob", "text": "Clean math, please add edge case test.", "file": "src/ticks.py"}],
        },
        {
            "id": "PR-202",
            "title": "Throttle aperiodic spinners to 1Hz",
            "author": "devon",
            "branch": "fix/spinner-rate",
            "status": "Open",
            "ci": "Passing",
            "review_state": "Pending",
            "files": [
                {"path": "src/gate.py", "diff": "- if freq > 2.0:\n+ if freq > 4.0 and not is_periodic:\n+     return throttle_1hz(cell)"},
            ],
            "comments": [],
        },
        {
            "id": "PR-203",
            "title": "Update README benchmark numbers",
            "author": "lin",
            "branch": "docs/bench",
            "status": "Open",
            "ci": "Failing",
            "review_state": "Changes Requested",
            "files": [
                {"path": "README.md", "diff": "- p99: 48ms\n+ p99: 31ms"},
            ],
            "comments": [{"author": "marco", "text": "CI link checker failed on local anchor.", "file": "README.md"}],
        },
        {
            "id": "PR-204",
            "title": "Drop unused fallback constant",
            "author": "marco",
            "branch": "chore/cleanup",
            "status": "Merged",
            "ci": "Passing",
            "review_state": "Approved",
            "files": [
                {"path": "src/config.py", "diff": "- LEGACY_TIMEOUT = 10"},
            ],
            "comments": [],
        },
    ]
    _ = rng.random()
    return {"prs": prs}


def build_initial_state(app_id: str, seed: int = 42) -> dict[str, Any]:
    """Return a fresh, deterministic seeded backend state dict for any registered app."""
    get_app_spec(app_id)
    rng = random.Random(f"{app_id}:{seed}")
    if app_id == "crm":
        return _build_crm_state(rng)
    if app_id == "kanban":
        return _build_kanban_state(rng)
    if app_id == "workspace":
        return _build_workspace_state(rng)
    if app_id == "commerce_docs":
        return _build_commerce_docs_state(rng)
    if app_id == "file_manager":
        return _build_file_manager_state(rng)
    if app_id == "code_review":
        return _build_code_review_state(rng)
    raise ValueError(f"Unhandled app_id={app_id!r}")
