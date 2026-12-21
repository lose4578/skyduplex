"""100 deterministic training task templates (4 train apps x 25) + 16 held-out eval templates (2 eval apps x 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

CheckerFn = Callable[[dict[str, Any], dict[str, Any]], bool]


@dataclass(frozen=True)
class RefAction:
    """One deterministic reference action for Gate 1 API replay (and optional teacher bootstrap)."""

    method: str
    path: str
    body: dict[str, Any] = field(default_factory=dict)
    ui_selector: str | None = None
    action_type: str = "api"
    text: str | None = None
    is_idempotent: bool = True


@dataclass(frozen=True)
class TaskTemplate:
    template_id: str
    app_id: str
    eval_only: bool
    category: str
    goal: str
    is_non_idempotent: bool
    reference_actions: tuple[RefAction, ...]
    checker: CheckerFn
    description: str = ""
    ui_steps: tuple[dict[str, Any], ...] = ()

    def verify(self, initial_state: dict[str, Any], final_state: dict[str, Any]) -> bool:
        try:
            return bool(self.checker(initial_state, final_state))
        except Exception:
            return False


def _find(items: list[dict[str, Any]], key: str, value: Any) -> dict[str, Any] | None:
    return next((x for x in items if x.get(key) == value), None)


def _build_crm_templates() -> list[TaskTemplate]:
    out: list[TaskTemplate] = []
    # 1-6: Update customer status
    status_updates = [
        ("CUST-1002", "Active", "Activate Ben Patel's account (CUST-1002)."),
        ("CUST-1003", "Active", "Reactivate Clara Kim's account (CUST-1003)."),
        ("CUST-1001", "Pending", "Set Alice Chen's account (CUST-1001) status to Pending."),
        ("CUST-1004", "Inactive", "Mark David Lopez (CUST-1004) as Inactive."),
        ("CUST-1006", "Active", "Approve and activate Frank Wang (CUST-1006)."),
        ("CUST-1005", "Active", "Win back Elena Smith (CUST-1005) by changing status to Active."),
    ]
    for i, (cid, new_st, goal) in enumerate(status_updates, 1):
        out.append(
            TaskTemplate(
                template_id=f"crm_{i:02d}_status_{cid.lower()}",
                app_id="crm",
                eval_only=False,
                category="update_status",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/crm/customers/{cid}", {"status": new_st}, f'[data-testid="crm-edit-{cid}"]'),),
                checker=lambda init, fin, _c=cid, _s=new_st: (_find(fin["customers"], "id", _c) or {}).get("status") == _s and (_find(init["customers"], "id", _c) or {}).get("status") != _s,
            )
        )
    # 7-11: Update customer tier
    tier_updates = [
        ("CUST-1002", "Enterprise", "Upgrade Ben Patel (CUST-1002) to Enterprise tier."),
        ("CUST-1003", "Pro", "Upgrade Clara Kim (CUST-1003) from Starter to Pro tier."),
        ("CUST-1006", "Pro", "Move Frank Wang (CUST-1006) to the Pro tier."),
        ("CUST-1001", "Pro", "Downgrade Alice Chen (CUST-1001) to Pro tier."),
        ("CUST-1005", "Enterprise", "Upgrade Elena Smith (CUST-1005) to Enterprise tier."),
    ]
    for idx, (cid, new_t, goal) in enumerate(tier_updates, 7):
        out.append(
            TaskTemplate(
                template_id=f"crm_{idx:02d}_tier_{cid.lower()}",
                app_id="crm",
                eval_only=False,
                category="update_tier",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/crm/customers/{cid}", {"tier": new_t}, f'[data-testid="crm-edit-{cid}"]'),),
                checker=lambda init, fin, _c=cid, _t=new_t: (_find(fin["customers"], "id", _c) or {}).get("tier") == _t and (_find(init["customers"], "id", _c) or {}).get("tier") != _t,
            )
        )
    # 12-16: Update MRR & owner
    mrr_owner = [
        ("CUST-1001", {"mrr": 3200}, "Update Alice Chen (CUST-1001) MRR to $3200."),
        ("CUST-1002", {"mrr": 899, "owner": "Sarah"}, "Set Ben Patel (CUST-1002) MRR to $899 and reassign owner to Sarah."),
        ("CUST-1003", {"mrr": 199, "owner": "Marco"}, "Update Clara Kim (CUST-1003) MRR to $199 and owner to Marco."),
        ("CUST-1004", {"owner": "Lin"}, "Reassign David Lopez (CUST-1004) to account owner Lin."),
        ("CUST-1006", {"mrr": 450, "notes": "Annual renewal signed"}, "Set Frank Wang (CUST-1006) MRR to $450 with note 'Annual renewal signed'."),
    ]
    for idx, (cid, patch, goal) in enumerate(mrr_owner, 12):
        out.append(
            TaskTemplate(
                template_id=f"crm_{idx:02d}_fields_{cid.lower()}",
                app_id="crm",
                eval_only=False,
                category="update_fields",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/crm/customers/{cid}", dict(patch), f'[data-testid="crm-edit-{cid}"]'),),
                checker=lambda init, fin, _c=cid, _p=patch: all((_find(fin["customers"], "id", _c) or {}).get(k) == v for k, v in _p.items()),
            )
        )
    # 17-21: Create new customer (non-idempotent!)
    new_custs = [
        ("Nova Reed", "nova.reed@orbit.local", "Orbit Systems", "Enterprise", "Active", 3500, "Sarah"),
        ("Owen Park", "owen.park@delta.local", "Delta Grid", "Pro", "Pending", 750, "Devon"),
        ("Priya Das", "priya.das@lumen.local", "Lumen Tech", "Starter", "Active", 149, "Lin"),
        ("Quinn Cole", "quinn.cole@apex.local", "Apex Freight", "Enterprise", "Active", 4200, "Marco"),
        ("Rita Vega", "rita.vega@solaris.local", "Solaris Cloud", "Pro", "Active", 920, "Sarah"),
    ]
    for idx, (name, email, comp, tier, st, mrr, owner) in enumerate(new_custs, 17):
        body = {"name": name, "email": email, "company": comp, "tier": tier, "status": st, "mrr": mrr, "owner": owner}
        out.append(
            TaskTemplate(
                template_id=f"crm_{idx:02d}_create_{name.split()[0].lower()}",
                app_id="crm",
                eval_only=False,
                category="create_customer",
                goal=f"Create a new {tier} customer named {name} ({email}) at {comp} with status {st}, MRR ${mrr}, owned by {owner}.",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", "/api/crm/customers", body, '[data-testid="crm-new-btn"]', is_idempotent=False),),
                checker=lambda init, fin, _e=email, _n=name, _m=mrr: any(c["email"] == _e and c["name"] == _n and c["mrr"] == _m for c in fin["customers"]) and len(fin["customers"]) == len(init["customers"]) + 1,
            )
        )
    # 22-25: Destructive delete customer (non-idempotent!)
    for idx, (cid, cname) in enumerate([("CUST-1003", "Clara Kim"), ("CUST-1005", "Elena Smith"), ("CUST-1006", "Frank Wang"), ("CUST-1002", "Ben Patel")], 22):
        out.append(
            TaskTemplate(
                template_id=f"crm_{idx:02d}_delete_{cid.lower()}",
                app_id="crm",
                eval_only=False,
                category="delete_customer",
                goal=f"Permanently delete customer {cname} ({cid}) and confirm deletion.",
                is_non_idempotent=True,
                reference_actions=(RefAction("DELETE", f"/api/crm/customers/{cid}", {}, f'[data-testid="crm-delete-{cid}"]', is_idempotent=False),),
                checker=lambda init, fin, _c=cid: _find(fin["customers"], "id", _c) is None and _c in fin.get("deleted_ids", []),
            )
        )
    assert len(out) == 25
    return out


def _build_kanban_templates() -> list[TaskTemplate]:
    out: list[TaskTemplate] = []
    # 1-8: Move ticket status across columns
    moves = [
        ("ISS-101", "In Progress", "Move ticket ISS-101 from Backlog to In Progress."),
        ("ISS-102", "Review", "Move ticket ISS-102 to Review."),
        ("ISS-103", "Done", "Mark ticket ISS-103 as Done."),
        ("ISS-105", "In Progress", "Start work on critical bug ISS-105 (move to In Progress)."),
        ("ISS-106", "Review", "Move ISS-106 to Review column."),
        ("ISS-107", "Done", "Complete ISS-107 by moving it to Done."),
        ("ISS-108", "In Progress", "Move documentation task ISS-108 to In Progress."),
        ("ISS-112", "Done", "Move ISS-112 to Done."),
    ]
    for i, (tid, st, goal) in enumerate(moves, 1):
        out.append(
            TaskTemplate(
                template_id=f"kanban_{i:02d}_move_{tid.lower()}",
                app_id="kanban",
                eval_only=False,
                category="move_ticket",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/kanban/tickets/{tid}", {"status": st}, f'[data-testid="kb-card-{tid}"]'),),
                checker=lambda init, fin, _t=tid, _s=st: (_find(fin["tickets"], "id", _t) or {}).get("status") == _s and (_find(init["tickets"], "id", _t) or {}).get("status") != _s,
            )
        )
    # 9-13: Priority & assignee updates
    updates = [
        ("ISS-102", {"priority": "Critical"}, "Escalate ISS-102 priority to Critical."),
        ("ISS-103", {"assignee": "Sarah"}, "Reassign ISS-103 to Sarah."),
        ("ISS-108", {"priority": "High", "assignee": "Devon"}, "Raise ISS-108 priority to High and assign to Devon."),
        ("ISS-109", {"priority": "High"}, "Set ISS-109 priority to High."),
        ("ISS-111", {"assignee": "Marco", "status": "In Progress"}, "Assign ISS-111 to Marco and move to In Progress."),
    ]
    for i, (tid, patch, goal) in enumerate(updates, 9):
        out.append(
            TaskTemplate(
                template_id=f"kanban_{i:02d}_update_{tid.lower()}",
                app_id="kanban",
                eval_only=False,
                category="update_ticket",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/kanban/tickets/{tid}", dict(patch), f'[data-testid="kb-card-{tid}"]'),),
                checker=lambda init, fin, _t=tid, _p=patch: all((_find(fin["tickets"], "id", _t) or {}).get(k) == v for k, v in _p.items()),
            )
        )
    # 14-18: Create ticket (non-idempotent)
    new_tickets = [
        ("Add keyboard help overlay", "Backlog", "Low", "Sarah"),
        ("Fix SSE reconnect timeout", "In Progress", "Critical", "Devon"),
        ("Prune stale session tokens", "Backlog", "High", "Lin"),
        ("Add table column resize", "Review", "Medium", "Marco"),
        ("Export audit log to JSON", "Backlog", "High", "Sarah"),
    ]
    for i, (title, st, prio, asgn) in enumerate(new_tickets, 14):
        body = {"title": title, "status": st, "priority": prio, "assignee": asgn}
        out.append(
            TaskTemplate(
                template_id=f"kanban_{i:02d}_create",
                app_id="kanban",
                eval_only=False,
                category="create_ticket",
                goal=f"Create a new {prio} priority ticket titled '{title}' in {st}, assigned to {asgn}.",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", "/api/kanban/tickets", body, '[data-testid="kb-new-btn"]', is_idempotent=False),),
                checker=lambda init, fin, _ti=title, _p=prio, _a=asgn: any(t["title"] == _ti and t["priority"] == _p and t["assignee"] == _a for t in fin["tickets"]) and len(fin["tickets"]) == len(init["tickets"]) + 1,
            )
        )
    # 19-22: Add comments (non-idempotent)
    comments = [
        ("ISS-101", "Confirmed reproduction on page 2 with empty query."),
        ("ISS-102", "Shortcut Ctrl+K verified in Chromium headless."),
        ("ISS-105", "Patched focus return handler; needs QA pass."),
        ("ISS-112", "Deduplicated toast key using sequence id."),
    ]
    for i, (tid, text) in enumerate(comments, 19):
        out.append(
            TaskTemplate(
                template_id=f"kanban_{i:02d}_comment_{tid.lower()}",
                app_id="kanban",
                eval_only=False,
                category="add_comment",
                goal=f"Add a comment to {tid}: '{text}'",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", f"/api/kanban/tickets/{tid}/comments", {"author": "Agent", "text": text}, f'[data-testid="kb-card-{tid}"]', is_idempotent=False),),
                checker=lambda init, fin, _t=tid, _tx=text: any(c.get("text") == _tx for c in (_find(fin["tickets"], "id", _t) or {}).get("comments", [])) and len((_find(fin["tickets"], "id", _t) or {}).get("comments", [])) == len((_find(init["tickets"], "id", _t) or {}).get("comments", [])) + 1,
            )
        )
    # 23-25: Delete tickets (non-idempotent)
    for i, tid in enumerate(["ISS-108", "ISS-104", "ISS-110"], 23):
        out.append(
            TaskTemplate(
                template_id=f"kanban_{i:02d}_delete_{tid.lower()}",
                app_id="kanban",
                eval_only=False,
                category="delete_ticket",
                goal=f"Delete obsolete ticket {tid}.",
                is_non_idempotent=True,
                reference_actions=(RefAction("DELETE", f"/api/kanban/tickets/{tid}", {}, f'[data-testid="kb-card-{tid}"]', is_idempotent=False),),
                checker=lambda init, fin, _t=tid: _find(fin["tickets"], "id", _t) is None and _t in fin.get("deleted_ids", []),
            )
        )
    assert len(out) == 25
    return out


def _build_workspace_templates() -> list[TaskTemplate]:
    out: list[TaskTemplate] = []
    # 1-6: Move emails to Archive or Trash
    moves = [
        ("EM-1", "Archive", "Archive the 'Q4 Launch Checklist' email (EM-1)."),
        ("EM-2", "Archive", "Move 'Design Review Notes' (EM-2) to Archive."),
        ("EM-3", "Archive", "Archive invoice email EM-3."),
        ("EM-5", "Trash", "Delete the Holiday Schedule Update email (EM-5) to Trash."),
        ("EM-4", "Archive", "Archive release blocker email EM-4."),
        ("EM-6", "Trash", "Move draft EM-6 to Trash."),
    ]
    for i, (eid, dest, goal) in enumerate(moves, 1):
        out.append(
            TaskTemplate(
                template_id=f"ws_{i:02d}_move_{eid.lower()}",
                app_id="workspace",
                eval_only=False,
                category="move_email",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/workspace/emails/{eid}", {"folder": dest}, f'[data-testid="ws-archive-{eid}"]'),),
                checker=lambda init, fin, _e=eid, _d=dest: (_find(fin["emails"], "id", _e) or {}).get("folder") == _d and (_find(init["emails"], "id", _e) or {}).get("folder") != _d,
            )
        )
    # 7-11: Star / read state
    flags = [
        ("EM-2", {"starred": True}, "Star the Design Review Notes email (EM-2)."),
        ("EM-3", {"starred": True}, "Star Monthly Invoice #4412 (EM-3)."),
        ("EM-1", {"unread": False}, "Mark Q4 Launch Checklist (EM-1) as read."),
        ("EM-4", {"unread": False}, "Open and mark Release Blocker ISS-105 (EM-4) as read."),
        ("EM-1", {"starred": False}, "Unstar email EM-1."),
    ]
    for i, (eid, patch, goal) in enumerate(flags, 7):
        out.append(
            TaskTemplate(
                template_id=f"ws_{i:02d}_flag_{eid.lower()}",
                app_id="workspace",
                eval_only=False,
                category="flag_email",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/workspace/emails/{eid}", dict(patch), f'[data-testid="ws-star-{eid}"]'),),
                checker=lambda init, fin, _e=eid, _p=patch: all((_find(fin["emails"], "id", _e) or {}).get(k) == v for k, v in _p.items()) and any((_find(init["emails"], "id", _e) or {}).get(k) != v for k, v in _p.items()),
            )
        )
    # 12-18: Send emails (non-idempotent!)
    sends = [
        ("ops@northstar.local", "Re: Q4 Launch Signoff", "Confirmed for Friday 5 PM."),
        ("sarah@deskflow.local", "Design Tokens Ready", "Uploaded refreshed spacing tokens."),
        ("devon@deskflow.local", "ISS-105 Fix Status", "PR review scheduled for afternoon."),
        ("billing@cloud.local", "Invoice #4412 Receipt", "Approved by finance."),
        ("lin@deskflow.local", "Sprint Capacity Confirmed", "Allocated 34 points."),
        ("marco@deskflow.local", "Deploy Window", "Green light for 18:00 UTC."),
        ("hr@deskflow.local", "PTO Notice", "Out of office Dec 24."),
    ]
    for i, (to, subj, body_txt) in enumerate(sends, 12):
        out.append(
            TaskTemplate(
                template_id=f"ws_{i:02d}_send_mail",
                app_id="workspace",
                eval_only=False,
                category="send_email",
                goal=f"Send an email to {to} with subject '{subj}' and body '{body_txt}'.",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", "/api/workspace/emails/send", {"to": to, "subject": subj, "body": body_txt}, '[data-testid="ws-compose-btn"]', is_idempotent=False),),
                checker=lambda init, fin, _to=to, _s=subj: any(x["to"] == _to and x["subject"] == _s for x in fin.get("sent_log", [])) and len(fin.get("sent_log", [])) == len(init.get("sent_log", [])) + 1,
            )
        )
    # 19-23: Create calendar events (non-idempotent)
    events = [
        ("Architecture Review", "2026-12-23", "11:00", "60m", "Room D"),
        ("Customer Onboarding", "2026-12-24", "14:30", "45m", "Call 1"),
        ("Security Triage", "2026-12-26", "09:30", "30m", "Room A"),
        ("Release Retro", "2026-12-28", "16:00", "60m", "Main Hall"),
        ("Budget Check-in", "2026-12-29", "10:30", "30m", "Room B"),
    ]
    for i, (title, dt, tm, dur, loc) in enumerate(events, 19):
        out.append(
            TaskTemplate(
                template_id=f"ws_{i:02d}_create_event",
                app_id="workspace",
                eval_only=False,
                category="create_event",
                goal=f"Schedule a calendar event '{title}' on {dt} at {tm} ({dur}) in {loc}.",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", "/api/workspace/events", {"title": title, "date": dt, "time": tm, "duration": dur, "location": loc}, '[data-testid="ws-new-event-btn"]', is_idempotent=False),),
                checker=lambda init, fin, _ti=title, _d=dt, _tm=tm: any(e["title"] == _ti and e["date"] == _d and e["time"] == _tm for e in fin["events"]) and len(fin["events"]) == len(init["events"]) + 1,
            )
        )
    # 24-25: Delete calendar events
    for i, evid in enumerate(["EV-2", "EV-4"], 24):
        out.append(
            TaskTemplate(
                template_id=f"ws_{i:02d}_delete_event_{evid.lower()}",
                app_id="workspace",
                eval_only=False,
                category="delete_event",
                goal=f"Remove calendar event {evid} from the schedule.",
                is_non_idempotent=True,
                reference_actions=(RefAction("DELETE", f"/api/workspace/events/{evid}", {}, f'[data-testid="ws-ev-del-{evid}"]', is_idempotent=False),),
                checker=lambda init, fin, _id=evid: _find(fin["events"], "id", _id) is None and len(fin["events"]) == len(init["events"]) - 1,
            )
        )
    assert len(out) == 25
    return out


def _build_commerce_docs_templates() -> list[TaskTemplate]:
    out: list[TaskTemplate] = []
    # 1-7: Add products to cart
    cart_items = [
        ("PRD-1", 1, "Add 1 Mechanical Keyboard Pro (PRD-1) to cart."),
        ("PRD-2", 2, "Add 2 Ergonomic Laptop Stands (PRD-2) to cart."),
        ("PRD-3", 1, "Add 1 Noise-Cancel Headset (PRD-3) to cart."),
        ("PRD-4", 3, "Add 3 USB-C 10-Port Docks (PRD-4) to cart."),
        ("PRD-5", 1, "Add 1 4K Studio Monitor (PRD-5) to cart."),
        ("PRD-6", 2, "Add 2 Desk Lamp LED Bars (PRD-6) to cart."),
        ("PRD-8", 1, "Add 1 Compact Condenser Mic (PRD-8) to cart."),
    ]
    for i, (pid, qty, goal) in enumerate(cart_items, 1):
        out.append(
            TaskTemplate(
                template_id=f"cd_{i:02d}_cart_{pid.lower()}",
                app_id="commerce_docs",
                eval_only=False,
                category="add_cart",
                goal=goal,
                is_non_idempotent=False,
                reference_actions=(RefAction("POST", "/api/commerce/cart", {"product_id": pid, "qty": qty}, f'[data-testid="cd-add-{pid}"]'),),
                checker=lambda init, fin, _p=pid, _q=qty: (_find(fin["cart"], "product_id", _p) or {}).get("qty", 0) >= _q,
            )
        )
    # 8-13: Place full non-idempotent checkout order
    orders = [
        ("PRD-1", 1, "100 Market St, Suite 4"),
        ("PRD-3", 2, "250 Pine Ave, Floor 3"),
        ("PRD-5", 1, "88 Harbor Blvd"),
        ("PRD-7", 2, "420 Oak Dr, Lab B"),
        ("PRD-2", 1, "19 Cedar Ln"),
        ("PRD-4", 2, "770 Vector Way"),
    ]
    for i, (pid, qty, addr) in enumerate(orders, 8):
        out.append(
            TaskTemplate(
                template_id=f"cd_{i:02d}_order_{pid.lower()}",
                app_id="commerce_docs",
                eval_only=False,
                category="place_order",
                goal=f"Add {qty}x {pid} to cart and place the order shipped to '{addr}'.",
                is_non_idempotent=True,
                reference_actions=(
                    RefAction("POST", "/api/commerce/cart", {"product_id": pid, "qty": qty}, f'[data-testid="cd-add-{pid}"]'),
                    RefAction("POST", "/api/commerce/orders", {"shipping_address": addr}, '[data-testid="cd-checkout-btn"]', is_idempotent=False),
                ),
                checker=lambda init, fin, _p=pid, _q=qty, _a=addr: (
                    len(fin["orders"]) == len(init["orders"]) + 1
                    and fin["orders"][-1]["shipping_address"] == _a
                    and any(it["product_id"] == _p and it["qty"] == _q for it in fin["orders"][-1]["items"])
                ),
            )
        )
    # 14-19: Edit inline document
    docs = [
        ("Q1 Hardware Budget", "Finalize server rack quotes by Jan 10."),
        ("Monitor Procurement", "Approve 4K Studio Monitor order for design pod."),
        ("Audio Gear Spec", "Standardize on Noise-Cancel Headset for support team."),
        ("Office Ergonomics", "Order laptop stands and trackball mice."),
        ("Vendor SLA Notes", "Require 2-day replacement SLA on docks."),
        ("Launch Readiness", "All hardware units staged and labeled."),
    ]
    for i, (title, body_txt) in enumerate(docs, 14):
        out.append(
            TaskTemplate(
                template_id=f"cd_{i:02d}_doc_edit",
                app_id="commerce_docs",
                eval_only=False,
                category="edit_doc",
                goal=f"Update the inline document title to '{title}' and body to '{body_txt}', then save.",
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", "/api/commerce/doc", {"title": title, "body": body_txt}, '[data-testid="cd-doc-save-btn"]'),),
                checker=lambda init, fin, _t=title, _b=body_txt: fin.get("doc_title") == _t and fin.get("doc_body") == _b and fin.get("doc_saved_count", 0) > init.get("doc_saved_count", 0),
            )
        )
    # 20-25: Add rows to budget spreadsheet
    rows = [
        ("Keyboards", 10, 149),
        ("USB Cables", 25, 12),
        ("Webcams", 6, 89),
        ("Desk Lamps", 8, 54),
        ("Microphones", 4, 129),
        ("Laptop Stands", 7, 69),
    ]
    for i, (item, qty, price) in enumerate(rows, 20):
        out.append(
            TaskTemplate(
                template_id=f"cd_{i:02d}_sheet_row",
                app_id="commerce_docs",
                eval_only=False,
                category="add_sheet_row",
                goal=f"Add spreadsheet row: item '{item}', qty {qty}, unit price ${price}.",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", "/api/commerce/sheet", {"item": item, "qty": qty, "unit_price": price}, '[data-testid="cd-row-add"]', is_idempotent=False),),
                checker=lambda init, fin, _it=item, _q=qty, _pr=price: any(r["item"] == _it and r["qty"] == _q and r["unit_price"] == _pr for r in fin["sheet_rows"]) and len(fin["sheet_rows"]) == len(init["sheet_rows"]) + 1,
            )
        )
    assert len(out) == 25
    return out


def _build_eval_templates() -> list[TaskTemplate]:
    """16 STRICTLY HELD-OUT eval templates across `file_manager` and `code_review`."""
    out: list[TaskTemplate] = []
    # File Manager (8)
    fm_mkdirs = [("Designs", "/"), ("Invoices", "/"), ("Backups", "/Archive")]
    for i, (name, path) in enumerate(fm_mkdirs, 1):
        out.append(
            TaskTemplate(
                template_id=f"eval_fm_{i:02d}_mkdir",
                app_id="file_manager",
                eval_only=True,
                category="create_folder",
                goal=f"Create a new folder named '{name}' inside '{path}'.",
                is_non_idempotent=True,
                reference_actions=(RefAction("POST", "/api/fm/folders", {"name": name, "path": path}, '[data-testid="fm-new-folder-btn"]', is_idempotent=False),),
                checker=lambda init, fin, _n=name, _p=path: any(x["name"] == _n and x["path"] == _p and x["kind"] == "folder" for x in fin["items"]),
            )
        )
    fm_renames = [("F-4", "roadmap_2027.md"), ("F-5", "budget_final.csv"), ("F-6", "sync_notes.txt")]
    for i, (fid, new_name) in enumerate(fm_renames, 4):
        out.append(
            TaskTemplate(
                template_id=f"eval_fm_{i:02d}_rename",
                app_id="file_manager",
                eval_only=True,
                category="rename_file",
                goal=f"Rename file {fid} to '{new_name}'.",
                is_non_idempotent=False,
                reference_actions=(RefAction("PUT", f"/api/fm/items/{fid}", {"name": new_name}, f'[data-testid="fm-rename-{fid}"]'),),
                checker=lambda init, fin, _f=fid, _n=new_name: (_find(fin["items"], "id", _f) or {}).get("name") == _n,
            )
        )
    for i, fid in enumerate(["F-5", "F-8"], 7):
        out.append(
            TaskTemplate(
                template_id=f"eval_fm_{i:02d}_delete",
                app_id="file_manager",
                eval_only=True,
                category="delete_file",
                goal=f"Delete file {fid}.",
                is_non_idempotent=True,
                reference_actions=(RefAction("DELETE", f"/api/fm/items/{fid}", {}, f'[data-testid="fm-del-{fid}"]', is_idempotent=False),),
                checker=lambda init, fin, _f=fid: _find(fin["items"], "id", _f) is None and _f in fin.get("deleted_ids", []),
            )
        )
    # Code Review (8)
    cr_tasks = [
        ("eval_cr_01_approve_201", "PUT", "/api/cr/prs/PR-201", {"review_state": "Approved"}, "Approve PR-201.", False, lambda i, f: (_find(f["prs"], "id", "PR-201") or {}).get("review_state") == "Approved"),
        ("eval_cr_02_approve_202", "PUT", "/api/cr/prs/PR-202", {"review_state": "Approved"}, "Approve PR-202.", False, lambda i, f: (_find(f["prs"], "id", "PR-202") or {}).get("review_state") == "Approved"),
        ("eval_cr_03_req_changes_201", "PUT", "/api/cr/prs/PR-201", {"review_state": "Changes Requested"}, "Request changes on PR-201.", False, lambda i, f: (_find(f["prs"], "id", "PR-201") or {}).get("review_state") == "Changes Requested"),
        ("eval_cr_04_req_changes_202", "PUT", "/api/cr/prs/PR-202", {"review_state": "Changes Requested"}, "Request changes on PR-202.", False, lambda i, f: (_find(f["prs"], "id", "PR-202") or {}).get("review_state") == "Changes Requested"),
        ("eval_cr_05_merge_201", "POST", "/api/cr/prs/PR-201/merge", {}, "Merge passing pull request PR-201.", True, lambda i, f: (_find(f["prs"], "id", "PR-201") or {}).get("status") == "Merged"),
        ("eval_cr_06_merge_202", "POST", "/api/cr/prs/PR-202/merge", {}, "Merge passing pull request PR-202.", True, lambda i, f: (_find(f["prs"], "id", "PR-202") or {}).get("status") == "Merged"),
        ("eval_cr_07_comment_201", "POST", "/api/cr/prs/PR-201/comments", {"author": "reviewer", "text": "LGTM after padding unit test."}, "Post comment 'LGTM after padding unit test.' on PR-201.", True, lambda i, f: any(c.get("text") == "LGTM after padding unit test." for c in (_find(f["prs"], "id", "PR-201") or {}).get("comments", []))),
        ("eval_cr_08_comment_203", "POST", "/api/cr/prs/PR-203/comments", {"author": "reviewer", "text": "Please fix broken local anchor."}, "Post comment 'Please fix broken local anchor.' on PR-203.", True, lambda i, f: any(c.get("text") == "Please fix broken local anchor." for c in (_find(f["prs"], "id", "PR-203") or {}).get("comments", []))),
    ]
    for tid, method, path, body, goal, non_idem, chk in cr_tasks:
        out.append(
            TaskTemplate(
                template_id=tid,
                app_id="code_review",
                eval_only=True,
                category="code_review",
                goal=goal,
                is_non_idempotent=non_idem,
                reference_actions=(RefAction(method, path, body, is_idempotent=not non_idem),),
                checker=chk,
            )
        )
    assert len(out) == 16
    return out


TRAIN_TEMPLATES: tuple[TaskTemplate, ...] = tuple(
    _build_crm_templates()
    + _build_kanban_templates()
    + _build_workspace_templates()
    + _build_commerce_docs_templates()
)
EVAL_TEMPLATES: tuple[TaskTemplate, ...] = tuple(_build_eval_templates())
ALL_TEMPLATES: dict[str, TaskTemplate] = {t.template_id: t for t in TRAIN_TEMPLATES + EVAL_TEMPLATES}


def get_template(template_id: str) -> TaskTemplate:
    if template_id not in ALL_TEMPLATES:
        raise KeyError(f"Unknown template_id={template_id!r}")
    return ALL_TEMPLATES[template_id]


def list_templates(*, include_eval: bool = False, app_id: str | None = None) -> list[TaskTemplate]:
    pool = (TRAIN_TEMPLATES + EVAL_TEMPLATES) if include_eval else TRAIN_TEMPLATES
    if app_id is not None:
        pool = tuple(t for t in pool if t.app_id == app_id)
    return list(pool)
