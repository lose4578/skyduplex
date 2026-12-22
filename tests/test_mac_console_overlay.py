"""Pure helpers of the overlay console (no AppKit, no model)."""

from __future__ import annotations

from pathlib import Path

from skydive.mac.console_overlay import (
    ToastStack,
    bar_frame,
    bar_prefs,
    cocoa_to_quartz,
    load_prefs,
    orb_state,
    panel_frame,
    save_prefs,
    toast_for_card,
)
from skydive.mac.console_ui import Card, Timeline

VF = (0.0, 0.0, 1470.0, 925.0)  # visible frame (Cocoa, bottom-left origin)


def test_bar_defaults_to_bottom_centre_and_remembers_position(tmp_path: Path) -> None:
    x, y, w, h = bar_frame(VF, (620.0, 56.0))
    assert (w, h) == (620.0, 56.0) and abs(x + w / 2 - 735.0) < 1e-6 and y == 26.0
    moved = (700.0, 700.0, 620.0, 56.0)
    prefs = {"bar": bar_prefs(moved, VF), "expanded": True}
    save_prefs(prefs, tmp_path / "p.json")
    back = load_prefs(tmp_path / "p.json")
    assert back["expanded"] is True
    got = bar_frame(VF, (620.0, 56.0), back["bar"])
    assert all(abs(a - b) < 0.1 for a, b in zip(got, moved))
    # off-screen / other display sizes are clamped fully inside the visible frame
    fx = bar_frame(VF, (620.0, 56.0), {"fx": 1.4, "fy": -0.5})
    assert fx[0] + fx[2] <= VF[2] - 12.0 + 1e-6 and fx[1] >= 12.0
    assert bar_frame(VF, (620.0, 56.0), {"fx": "bad"})[1] == 26.0
    assert load_prefs(tmp_path / "missing.json") == {}


def test_panel_sits_above_the_bar_or_below_near_the_top() -> None:
    bar = bar_frame(VF, (620.0, 56.0))
    p = panel_frame(bar, VF, 400.0)
    assert p[0] == bar[0] and p[2] == bar[2] and p[1] == bar[1] + bar[3] + 10.0 and p[3] == 400.0
    top_bar = (425.0, 850.0, 620.0, 56.0)
    q = panel_frame(top_bar, VF, 400.0)
    assert q[1] + q[3] == top_bar[1] - 10.0 and q[3] == 400.0
    assert cocoa_to_quartz((10.0, 20.0, 100.0, 50.0), 956.0) == (10.0, 886.0, 100.0, 50.0)


def test_toasts_from_timeline_cards() -> None:
    tl = Timeline()
    tl.tick({"tick": 1, "mode": "say", "text": "Opening   Notes"})
    tl.tick({"tick": 2, "mode": "act", "action_text": "click(1,2)", "outcome": "blocked", "guard_status": "rejected: user_input_pending",
             "action": {"type": "click"}}, hold="composing")
    tl.tick({"tick": 3, "mode": "act", "action_text": "click(1,2)", "outcome": "executed", "guard_status": "dispatched", "action": {"type": "click"}})
    tl.tick({"tick": 4, "mode": "wait", "next_wait_sec": 1.0, "compacted": True, "kv_len": 1877})
    tl.end("Task 1 finished · 4 ticks · open replay ›")
    got = [toast_for_card(c) for c in tl.cards]
    say, held, executed, compacted, wait, end = got
    assert say is not None and say[0] == "Opening Notes" and say[1] == "accent"
    assert held is not None and held[0].startswith("Held · you were typing") and held[1] == "held"
    assert executed is None  # executed actions are shown by the markers on the page
    assert compacted is not None and compacted[0].startswith("Context compacted")
    assert wait is None
    assert end is not None and end[0] == "Task 1 finished · 4 ticks" and end[1] == "ok"
    assert toast_for_card(Card("think", "hmm")) is None and toast_for_card(Card("user", "hi")) is None


def test_toast_stack_sticky_first_expiry_and_cap() -> None:
    now = [100.0]
    ts = ToastStack(max_visible=2, clock=lambda: now[0])
    ts.push("a", ttl=2.0)
    now[0] += 0.5
    ts.push("b", ttl=2.0)
    ts.set_sticky("hold", "Paused", "held", "pause.circle.fill")
    now[0] += 0.5
    assert [t.text for t, _ in ts.live()] == ["Paused", "b", "a"]
    ts.set_sticky("hold", "Paused · 3 s", "held", "pause.circle.fill")  # updated in place
    ts.push("c", ttl=2.0)  # cap: the oldest transient goes
    assert [t.text for t, _ in ts.live()] == ["Paused · 3 s", "c", "b"]
    now[0] += 5.0
    assert [t.text for t, _ in ts.live()] == ["Paused · 3 s"]  # transients faded out, sticky stays
    ts.clear_sticky("hold")
    assert ts.live() == []


def test_orb_state() -> None:
    assert orb_state("loading", "Loading model…", "muted") == "loading"
    assert orb_state("idle", "Idle", "muted") == "idle"
    assert orb_state("error", "Error", "bad") == "error"
    assert orb_state("running", "Running", "ok") == "thinking"
    assert orb_state("running", "Running", "ok", acted_ago_s=0.2) == "acting"
    assert orb_state("running", "Waiting 4 s", "wait") == "waiting"
    assert orb_state("running", "Paused · composing", "held") == "paused"
    assert orb_state("running", "Held · mouse", "held") == "takeover"
    assert orb_state("running", "Held · console focus", "held") == "held"
    assert orb_state("stopping", "Stopping…", "bad") == "stopping"
