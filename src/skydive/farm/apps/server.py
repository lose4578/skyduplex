"""Zero-external-network multi-threaded HTTP server for deterministic Bucket 1 web apps."""

from __future__ import annotations

import copy
import json
import random
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .registry import (
    AppSpec,
    EVAL_MODAL_TEMPLATES,
    TRAIN_MODAL_TEMPLATES,
    build_initial_state,
    get_app_spec,
)
from .ui_eval import render_code_review_page, render_file_manager_page
from .ui_shared import build_layout_jitter_assets
from .ui_train import (
    render_commerce_docs_page,
    render_crm_page,
    render_kanban_page,
    render_workspace_page,
)

CSP_HEADER = "default-src 'self' 'unsafe-inline' data: blob:; connect-src 'self'; img-src 'self' data: blob:; font-src 'self' data:;"


def _render_app_html(
    app_id: str,
    theme: str,
    font_scale: float,
    layout_seed: int | None = None,
) -> str:
    if app_id == "crm":
        html = render_crm_page(theme, font_scale)
    elif app_id == "kanban":
        html = render_kanban_page(theme, font_scale)
    elif app_id == "workspace":
        html = render_workspace_page(theme, font_scale)
    elif app_id == "commerce_docs":
        html = render_commerce_docs_page(theme, font_scale)
    elif app_id == "file_manager":
        html = render_file_manager_page(theme, font_scale)
    elif app_id == "code_review":
        html = render_code_review_page(theme, font_scale)
    else:
        raise ValueError(f"Unknown app_id={app_id!r}")
    if layout_seed is not None:
        jitter_css, jitter_js = build_layout_jitter_assets(layout_seed)
        if jitter_css:
            html = html.replace("</style>", f"{jitter_css}</style>", 1)
        if jitter_js:
            html = html.replace("</body>", f"<script>{jitter_js}</script>\n</body>", 1)
    return html


def _state_fingerprint(state: dict[str, Any]) -> str:
    import hashlib

    blob = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


class _AppRuntime:
    def __init__(
        self,
        *,
        app_id: str,
        seed: int = 42,
        theme: str = "light",
        font_scale: float = 1.0,
        layout_seed: int | None = None,
        latency_min_ms: int = 50,
        latency_max_ms: int = 800,
        noop_prob: float = 0.0,
        simulate_latency: bool = True,
    ) -> None:
        self.spec: AppSpec = get_app_spec(app_id)
        self.app_id = app_id
        self.seed = seed
        self.theme = theme
        self.font_scale = font_scale
        self.layout_seed = layout_seed
        self.latency_min_ms = max(0, int(latency_min_ms))
        self.latency_max_ms = max(self.latency_min_ms, int(latency_max_ms))
        self.noop_prob = float(noop_prob)
        self.simulate_latency = simulate_latency
        self.lock = threading.RLock()
        self.rng = random.Random(f"runtime:{app_id}:{seed}")
        self.t0_monotonic = time.monotonic()
        self.state: dict[str, Any] = build_initial_state(app_id, seed)
        self.events: list[dict[str, Any]] = []
        self.perturb_commands: list[dict[str, Any]] = []
        self.seq = 0
        self.slow_spike_ms = 0

    def now_ms(self) -> float:
        return round((time.monotonic() - self.t0_monotonic) * 1000.0, 2)

    def reset(self, seed: int | None = None) -> None:
        with self.lock:
            if seed is not None:
                self.seed = seed
            self.rng = random.Random(f"runtime:{self.app_id}:{self.seed}")
            self.t0_monotonic = time.monotonic()
            self.state = build_initial_state(self.app_id, self.seed)
            self.events.clear()
            self.perturb_commands.clear()
            self.seq = 0
            self.slow_spike_ms = 0

    def record_event(self, kind: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            self.seq += 1
            ev = {
                "seq": self.seq,
                "t_ms": self.now_ms(),
                "kind": kind,
                "detail": detail or {},
                "fingerprint": _state_fingerprint(self.state),
            }
            self.events.append(ev)
            return ev

    def enqueue_perturbation(self, cmd: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.seq += 1
            entry = dict(cmd)
            entry["seq"] = self.seq
            entry["t_ms"] = self.now_ms()
            if entry.get("kind") == "s3_modal" and "template" not in entry:
                tid = entry.get("template_id")
                pool = TRAIN_MODAL_TEMPLATES + EVAL_MODAL_TEMPLATES
                found = next((t for t in pool if t.template_id == tid), None) if tid else None
                if found is None:
                    found = self.rng.choice(TRAIN_MODAL_TEMPLATES)
                entry["template"] = {
                    "template_id": found.template_id,
                    "eval_only": found.eval_only,
                    "severity": found.severity,
                    "title": found.title,
                    "body": found.body,
                    "primary_label": found.primary_label,
                    "secondary_label": found.secondary_label,
                    "accent_color": found.accent_color,
                }
            if entry.get("kind") == "set_noop_prob":
                self.noop_prob = float(entry.get("noop_prob", 0.0))
            if entry.get("kind") == "set_slow_spike":
                self.slow_spike_ms = int(entry.get("extra_ms", 0))
            self.perturb_commands.append(entry)
            self.events.append({"seq": self.seq, "t_ms": entry["t_ms"], "kind": f"perturb:{entry.get('kind')}", "detail": entry})
            return entry

    def maybe_sleep_latency(self, *, is_write: bool = False) -> None:
        if not self.simulate_latency:
            return
        with self.lock:
            lo = self.latency_min_ms
            hi = self.latency_max_ms
            extra = self.slow_spike_ms
            # Consume one-shot slow spike after applying once
            if extra > 0:
                self.slow_spike_ms = 0
            delay_ms = self.rng.randint(lo, hi) + (extra if is_write or extra > 0 else 0)
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)

    def handle_api(self, method: str, path: str, query: dict[str, list[str]], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # Control / introspection endpoints
        if path == "/__farm__/health":
            return 200, {"ok": True, "app_id": self.app_id, "eval_only": self.spec.eval_only, "seed": self.seed}
        if path == "/__farm__/state":
            with self.lock:
                return 200, {
                    "app_id": self.app_id,
                    "eval_only": self.spec.eval_only,
                    "seed": self.seed,
                    "fingerprint": _state_fingerprint(self.state),
                    "state": copy.deepcopy(self.state),
                }
        if path == "/__farm__/events":
            since = int((query.get("since") or ["0"])[0])
            with self.lock:
                return 200, {"events": [e for e in self.events if e["seq"] > since]}
        if path == "/__farm__/perturb_state":
            since = int((query.get("since") or ["0"])[0])
            with self.lock:
                return 200, {
                    "noop_prob": self.noop_prob,
                    "commands": [c for c in self.perturb_commands if c["seq"] > since],
                }
        if path == "/__farm__/reset" and method == "POST":
            self.reset(body.get("seed"))
            return 200, {"ok": True, "seed": self.seed}
        if path == "/__farm__/perturb" and method == "POST":
            entry = self.enqueue_perturbation(body)
            return 200, {"ok": True, "command": entry}
        if path == "/__farm__/event" and method == "POST":
            ev = self.record_event(str(body.get("kind") or "client"), body)
            return 200, {"ok": True, "event": ev}

        is_write = method in ("POST", "PUT", "DELETE", "PATCH")
        self.maybe_sleep_latency(is_write=is_write)

        with self.lock:
            # --- CRM ---
            if path == "/api/crm/customers" and method == "GET":
                return 200, {"customers": copy.deepcopy(self.state["customers"])}
            if path == "/api/crm/customers" and method == "POST":
                name = str(body.get("name") or "").strip()
                email = str(body.get("email") or "").strip()
                company = str(body.get("company") or "").strip()
                if not name or not company or "@" not in email:
                    return 400, {"error": "Name, valid email, and company required."}
                cid = f"CUST-{self.state['next_id']}"
                self.state["next_id"] += 1
                cust = {
                    "id": cid,
                    "name": name,
                    "email": email,
                    "company": company,
                    "tier": str(body.get("tier") or "Pro"),
                    "status": str(body.get("status") or "Active"),
                    "mrr": int(body.get("mrr") or 0),
                    "owner": str(body.get("owner") or "Sarah"),
                    "notes": str(body.get("notes") or ""),
                }
                self.state["customers"].insert(0, cust)
                self.record_event("crm:create_customer", {"id": cid})
                return 201, {"customer": copy.deepcopy(cust)}
            if path.startswith("/api/crm/customers/"):
                cid = path.rsplit("/", 1)[-1]
                idx = next((i for i, c in enumerate(self.state["customers"]) if c["id"] == cid), -1)
                if idx < 0:
                    return 404, {"error": f"Customer {cid} not found."}
                if method == "PUT":
                    c = self.state["customers"][idx]
                    for k in ("name", "email", "company", "tier", "status", "mrr", "owner", "notes"):
                        if k in body:
                            c[k] = int(body[k]) if k == "mrr" else str(body[k])
                    self.record_event("crm:update_customer", {"id": cid})
                    return 200, {"customer": copy.deepcopy(c)}
                if method == "DELETE":
                    self.state["customers"].pop(idx)
                    self.state["deleted_ids"].append(cid)
                    self.record_event("crm:delete_customer", {"id": cid})
                    return 200, {"ok": True, "deleted": cid}

            # --- Kanban ---
            if path == "/api/kanban/tickets" and method == "GET":
                return 200, {"tickets": copy.deepcopy(self.state["tickets"])}
            if path == "/api/kanban/tickets" and method == "POST":
                title = str(body.get("title") or "").strip()
                if not title:
                    return 400, {"error": "Title is required."}
                tid = f"ISS-{self.state['next_id']}"
                self.state["next_id"] += 1
                ticket = {
                    "id": tid,
                    "title": title,
                    "status": str(body.get("status") or "Backlog"),
                    "priority": str(body.get("priority") or "Medium"),
                    "assignee": str(body.get("assignee") or "Sarah"),
                    "label": str(body.get("label") or "general"),
                    "description": str(body.get("description") or ""),
                    "comments": [],
                }
                self.state["tickets"].append(ticket)
                self.record_event("kanban:create_ticket", {"id": tid})
                return 201, {"ticket": copy.deepcopy(ticket)}
            if path.startswith("/api/kanban/tickets/") and path.endswith("/comments") and method == "POST":
                tid = path.split("/")[-2]
                t = next((x for x in self.state["tickets"] if x["id"] == tid), None)
                if t is None:
                    return 404, {"error": f"Ticket {tid} not found."}
                text = str(body.get("text") or "").strip()
                if not text:
                    return 400, {"error": "Comment text required."}
                t.setdefault("comments", []).append({"author": str(body.get("author") or "Agent"), "text": text, "ts": "now"})
                self.record_event("kanban:add_comment", {"id": tid})
                return 201, {"ticket": copy.deepcopy(t)}
            if path.startswith("/api/kanban/tickets/"):
                tid = path.rsplit("/", 1)[-1]
                idx = next((i for i, x in enumerate(self.state["tickets"]) if x["id"] == tid), -1)
                if idx < 0:
                    return 404, {"error": f"Ticket {tid} not found."}
                if method == "PUT":
                    t = self.state["tickets"][idx]
                    for k in ("title", "status", "priority", "assignee", "label", "description"):
                        if k in body:
                            t[k] = str(body[k])
                    self.record_event("kanban:update_ticket", {"id": tid, "status": t["status"]})
                    return 200, {"ticket": copy.deepcopy(t)}
                if method == "DELETE":
                    self.state["tickets"].pop(idx)
                    self.state["deleted_ids"].append(tid)
                    self.record_event("kanban:delete_ticket", {"id": tid})
                    return 200, {"ok": True, "deleted": tid}

            # --- Workspace (Mail & Calendar) ---
            if path == "/api/workspace/data" and method == "GET":
                return 200, {"emails": copy.deepcopy(self.state["emails"]), "events": copy.deepcopy(self.state["events"])}
            if path == "/api/workspace/emails/send" and method == "POST":
                to = str(body.get("to") or "").strip()
                subject = str(body.get("subject") or "").strip()
                if "@" not in to or not subject:
                    return 400, {"error": "Valid recipient and subject required."}
                eid = f"EM-{self.state['next_email_id']}"
                self.state["next_email_id"] += 1
                msg = {
                    "id": eid, "folder": "Sent", "from": "me@deskflow.local",
                    "to": to, "subject": subject, "body": str(body.get("body") or ""),
                    "unread": False, "starred": False, "date": "Just now",
                }
                self.state["emails"].insert(0, msg)
                self.state["sent_log"].append({"id": eid, "to": to, "subject": subject})
                self.record_event("workspace:send_email", {"id": eid, "to": to})
                return 201, {"email": copy.deepcopy(msg)}
            if path.startswith("/api/workspace/emails/") and method == "PUT":
                eid = path.rsplit("/", 1)[-1]
                em = next((x for x in self.state["emails"] if x["id"] == eid), None)
                if em is None:
                    return 404, {"error": f"Email {eid} not found."}
                for k in ("folder", "unread", "starred"):
                    if k in body:
                        em[k] = body[k]
                self.record_event("workspace:update_email", {"id": eid, "folder": em["folder"]})
                return 200, {"email": copy.deepcopy(em)}
            if path == "/api/workspace/events" and method == "POST":
                title = str(body.get("title") or "").strip()
                if not title:
                    return 400, {"error": "Event title required."}
                evid = f"EV-{self.state['next_event_id']}"
                self.state["next_event_id"] += 1
                ev = {
                    "id": evid, "title": title,
                    "date": str(body.get("date") or "2026-12-23"),
                    "time": str(body.get("time") or "15:00"),
                    "duration": str(body.get("duration") or "30m"),
                    "attendees": str(body.get("attendees") or "Team"),
                    "location": str(body.get("location") or "Room C"),
                }
                self.state["events"].append(ev)
                self.record_event("workspace:create_event", {"id": evid})
                return 201, {"event": copy.deepcopy(ev)}
            if path.startswith("/api/workspace/events/") and method == "DELETE":
                evid = path.rsplit("/", 1)[-1]
                self.state["events"] = [x for x in self.state["events"] if x["id"] != evid]
                self.record_event("workspace:delete_event", {"id": evid})
                return 200, {"ok": True}

            # --- Commerce & Docs ---
            if path == "/api/commerce/data" and method == "GET":
                return 200, copy.deepcopy(self.state)
            if path == "/api/commerce/cart" and method == "POST":
                pid = str(body.get("product_id") or "")
                qty = max(1, int(body.get("qty") or 1))
                prod = next((p for p in self.state["products"] if p["id"] == pid), None)
                if prod is None:
                    return 404, {"error": f"Product {pid} not found."}
                existing = next((c for c in self.state["cart"] if c["product_id"] == pid), None)
                if existing:
                    existing["qty"] += qty
                else:
                    self.state["cart"].append({"product_id": pid, "qty": qty})
                self.record_event("commerce:add_cart", {"product_id": pid, "qty": qty})
                return 200, {"cart": copy.deepcopy(self.state["cart"])}
            if path == "/api/commerce/orders" and method == "POST":
                if not self.state["cart"]:
                    return 400, {"error": "Cart is empty."}
                addr = str(body.get("shipping_address") or "").strip()
                if not addr:
                    return 400, {"error": "Shipping address required."}
                total = 0
                for c in self.state["cart"]:
                    p = next((x for x in self.state["products"] if x["id"] == c["product_id"]), None)
                    if p:
                        total += p["price"] * c["qty"]
                        p["stock"] = max(0, p["stock"] - c["qty"])
                oid = f"ORD-{self.state['next_order_id']}"
                self.state["next_order_id"] += 1
                order = {"id": oid, "items": copy.deepcopy(self.state["cart"]), "total": total, "shipping_address": addr}
                self.state["orders"].append(order)
                self.state["cart"] = []
                self.record_event("commerce:place_order", {"id": oid, "total": total})
                return 201, {"order": copy.deepcopy(order)}
            if path == "/api/commerce/doc" and method == "PUT":
                if "title" in body:
                    self.state["doc_title"] = str(body["title"])
                if "body" in body:
                    self.state["doc_body"] = str(body["body"])
                self.state["doc_saved_count"] += 1
                self.record_event("commerce:save_doc", {"count": self.state["doc_saved_count"]})
                return 200, {"ok": True, "saved_count": self.state["doc_saved_count"]}
            if path == "/api/commerce/sheet" and method == "POST":
                item = str(body.get("item") or "").strip()
                if not item:
                    return 400, {"error": "Item required."}
                rid = f"R{self.state['next_row_id']}"
                self.state["next_row_id"] += 1
                row = {"id": rid, "item": item, "qty": int(body.get("qty") or 1), "unit_price": int(body.get("unit_price") or 0)}
                self.state["sheet_rows"].append(row)
                self.record_event("commerce:add_sheet_row", {"id": rid})
                return 201, {"row": copy.deepcopy(row)}

            # --- File Manager (EVAL ONLY) ---
            if path == "/api/fm/items" and method == "GET":
                return 200, {"items": copy.deepcopy(self.state["items"])}
            if path == "/api/fm/folders" and method == "POST":
                name = str(body.get("name") or "").strip()
                fpath = str(body.get("path") or "/")
                if not name:
                    return 400, {"error": "Folder name required."}
                fid = f"F-{self.state['next_id']}"
                self.state["next_id"] += 1
                it = {"id": fid, "name": name, "path": fpath, "kind": "folder", "size": 0, "modified": "2026-12-19"}
                self.state["items"].append(it)
                self.record_event("fm:create_folder", {"id": fid})
                return 201, {"item": copy.deepcopy(it)}
            if path.startswith("/api/fm/items/"):
                fid = path.rsplit("/", 1)[-1]
                idx = next((i for i, x in enumerate(self.state["items"]) if x["id"] == fid), -1)
                if idx < 0:
                    return 404, {"error": f"Item {fid} not found."}
                if method == "PUT":
                    if "name" in body:
                        self.state["items"][idx]["name"] = str(body["name"]).strip()
                    if "path" in body:
                        self.state["items"][idx]["path"] = str(body["path"]).strip()
                    self.record_event("fm:update_item", {"id": fid})
                    return 200, {"item": copy.deepcopy(self.state["items"][idx])}
                if method == "DELETE":
                    self.state["items"].pop(idx)
                    self.state["deleted_ids"].append(fid)
                    self.record_event("fm:delete_item", {"id": fid})
                    return 200, {"ok": True}

            # --- Code Review (EVAL ONLY) ---
            if path == "/api/cr/prs" and method == "GET":
                return 200, {"prs": copy.deepcopy(self.state["prs"])}
            if path.startswith("/api/cr/prs/") and path.endswith("/merge") and method == "POST":
                prid = path.split("/")[-2]
                pr = next((p for p in self.state["prs"] if p["id"] == prid), None)
                if pr is None:
                    return 404, {"error": f"PR {prid} not found."}
                if pr["ci"] != "Passing":
                    return 400, {"error": "Cannot merge PR with failing CI."}
                pr["status"] = "Merged"
                self.record_event("cr:merge_pr", {"id": prid})
                return 200, {"pr": copy.deepcopy(pr)}
            if path.startswith("/api/cr/prs/") and path.endswith("/comments") and method == "POST":
                prid = path.split("/")[-2]
                pr = next((p for p in self.state["prs"] if p["id"] == prid), None)
                if pr is None:
                    return 404, {"error": f"PR {prid} not found."}
                text = str(body.get("text") or "").strip()
                if not text:
                    return 400, {"error": "Comment required."}
                pr.setdefault("comments", []).append({"author": str(body.get("author") or "reviewer"), "text": text})
                self.record_event("cr:add_comment", {"id": prid})
                return 201, {"pr": copy.deepcopy(pr)}
            if path.startswith("/api/cr/prs/") and method == "PUT":
                prid = path.rsplit("/", 1)[-1]
                pr = next((p for p in self.state["prs"] if p["id"] == prid), None)
                if pr is None:
                    return 404, {"error": f"PR {prid} not found."}
                if "review_state" in body:
                    pr["review_state"] = str(body["review_state"])
                self.record_event("cr:update_pr", {"id": prid, "review_state": pr["review_state"]})
                return 200, {"pr": copy.deepcopy(pr)}

        return 404, {"error": f"Unknown endpoint: {method} {path}"}


class DeterministicAppServer:
    """Self-hosted deterministic local web app server (zero external network calls)."""

    def __init__(
        self,
        app_id: str,
        *,
        seed: int = 42,
        theme: str = "light",
        font_scale: float = 1.0,
        layout_seed: int | None = None,
        latency_min_ms: int = 50,
        latency_max_ms: int = 800,
        noop_prob: float = 0.0,
        simulate_latency: bool = True,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.runtime = _AppRuntime(
            app_id=app_id,
            seed=seed,
            theme=theme,
            font_scale=font_scale,
            layout_seed=layout_seed,
            latency_min_ms=latency_min_ms,
            latency_max_ms=latency_max_ms,
            noop_prob=noop_prob,
            simulate_latency=simulate_latency,
        )
        self.app_id = app_id
        self.eval_only = self.runtime.spec.eval_only
        self.host = host
        self._requested_port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("Server is not started.")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> "DeterministicAppServer":
        if self._httpd is not None:
            return self
        rt = self.runtime

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # silence noisy logs
                return

            def _send(self, code: int, content_type: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Security-Policy", CSP_HEADER)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _dispatch(self, method: str) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                query = urllib.parse.parse_qs(parsed.query)
                if method == "GET" and path in ("/", "/index.html"):
                    lseed = rt.layout_seed
                    if "layout_seed" in query and query["layout_seed"]:
                        raw_ls = query["layout_seed"][0].strip()
                        if raw_ls.lower() in ("none", ""):
                            lseed = None
                        else:
                            lseed = int(raw_ls)
                    html = _render_app_html(rt.app_id, rt.theme, rt.font_scale, layout_seed=lseed).encode("utf-8")
                    self._send(200, "text/html; charset=utf-8", html)
                    return
                if method == "GET" and path == "/favicon.ico":
                    self._send(204, "image/x-icon", b"")
                    return
                body: dict[str, Any] = {}
                length = int(self.headers.get("Content-Length") or "0")
                if length > 0:
                    raw = self.rfile.read(length)
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError:
                        body = {}
                code, resp = rt.handle_api(method, path, query, body)
                self._send(code, "application/json; charset=utf-8", json.dumps(resp, ensure_ascii=False).encode("utf-8"))

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        self._httpd = ThreadingHTTPServer((self.host, self._requested_port), Handler)
        self._httpd.daemon_threads = True
        self._httpd.handle_error = lambda request, client_address: None  # silence benign client reset noise
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_state(self) -> dict[str, Any]:
        with self.runtime.lock:
            return copy.deepcopy(self.runtime.state)

    def get_fingerprint(self) -> str:
        with self.runtime.lock:
            return _state_fingerprint(self.runtime.state)

    def get_events(self, since: int = 0) -> list[dict[str, Any]]:
        with self.runtime.lock:
            return [e for e in self.runtime.events if e["seq"] > since]

    def reset(self, seed: int | None = None) -> None:
        self.runtime.reset(seed)

    def perturb(self, cmd: dict[str, Any]) -> dict[str, Any]:
        return self.runtime.enqueue_perturbation(cmd)

    def api_call(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Direct in-process API invocation (useful for fast unit tests & 3-gate validator)."""
        return self.runtime.handle_api(method, path, {}, body or {})

    def __enter__(self) -> "DeterministicAppServer":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


def start_app_server(app_id: str, **kwargs: Any) -> DeterministicAppServer:
    return DeterministicAppServer(app_id, **kwargs).start()
