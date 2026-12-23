"""The overlay keeps out of the agent's way: the bar steps aside from recent targets, the
click-through status panel / HUD turn see-through under the cursor or the agent's target."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import pytest

from skydive.mac.console_overlay import _rect_dist, avoid_frame, panel_frame

VF = (0.0, 0.0, 1470.0, 912.0)  # Cocoa visible frame (bottom-left origin)
BAR = (620.0, 56.0)
HOME = (448.0, 148.0, 620.0, 56.0)  # the user's spot, over a chat app's input box


def test_rect_dist() -> None:
    r = (10.0, 10.0, 20.0, 20.0)
    assert _rect_dist((15.0, 15.0), r) == 0.0
    assert _rect_dist((40.0, 15.0), r) == pytest.approx(10.0)
    assert _rect_dist((33.0, 34.0), r) == pytest.approx(5.0)


def test_avoid_frame_keeps_home_when_targets_are_far_or_absent() -> None:
    assert avoid_frame(VF, BAR, HOME, []) == HOME
    assert avoid_frame(VF, BAR, HOME, [(200.0, 800.0)]) == HOME


def test_avoid_frame_moves_off_a_target_under_or_near_the_bar() -> None:
    for pt in [(967.0, 175.0), (967.0, 241.0)]:  # inside the bar / 37 pt above it
        dest = avoid_frame(VF, BAR, HOME, [pt])
        assert dest != HOME and _rect_dist(pt, dest) >= 64.0
        assert VF[0] <= dest[0] and dest[0] + dest[2] <= VF[0] + VF[2] and VF[1] <= dest[1] and dest[1] + dest[3] <= VF[1] + VF[3]


def test_avoid_frame_accounts_for_the_open_panel_and_all_recent_points() -> None:
    def extra(r: Tuple[float, float, float, float]) -> Any:
        return panel_frame(r, VF, 400.0)

    pts = [(967.0, 241.0), (700.0, 40.0)]  # input box, then something at the very bottom
    dest = avoid_frame(VF, BAR, HOME, pts, extra=extra)
    for p in pts:
        assert _rect_dist(p, dest) >= 64.0 and _rect_dist(p, extra(dest)) >= 64.0


def test_avoid_frame_falls_back_to_the_farthest_spot() -> None:
    pts = [(x, y) for x in range(0, 1471, 100) for y in range(0, 913, 100)]  # targets everywhere
    dest = avoid_frame(VF, BAR, HOME, pts)
    assert dest[2:] == (620.0, 56.0)  # one of the candidates, no exception


class _Win:
    def __init__(self, frame: Tuple[float, float, float, float]) -> None:
        self.f = frame
        self.alpha = 1.0
        self.ignores = False
        self.visible = True

    def frame(self) -> Any:
        x, y, w, h = self.f
        return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))

    def setFrame_display_(self, fr: Any, _d: bool) -> None:
        (x, y), (w, h) = fr
        self.f = (x, y, w, h)

    def setIgnoresMouseEvents_(self, v: bool) -> None:
        self.ignores = v

    def setAlphaValue_(self, a: float) -> None:
        self.alpha = a

    def animator(self) -> "_Win":
        return self

    def isVisible(self) -> bool:
        return self.visible


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit")
def test_dodge_steps_aside_peeks_and_goes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    AppKit = pytest.importorskip("AppKit")
    pytest.importorskip("PyObjCTools.AppHelper")
    from PyObjCTools import AppHelper

    from skydive.mac.console_overlay import OverlayConsoleUI, bar_prefs
    from skydive.mac.permissions import DisplayInfo

    monkeypatch.setenv("SKYDUPLEX_INPUT_HISTORY", str(tmp_path / "history.json"))
    monkeypatch.setattr(AppHelper, "callLater", lambda _d, fn, *a: fn(*a))
    AppKit.NSApplication.sharedApplication()
    logs: List[str] = []
    core = SimpleNamespace(controller=SimpleNamespace(dry_run=False), running=True, state="running", goal="", current_run_dir=None,
                           log=logs.append)
    ui = OverlayConsoleUI(core, target_display=DisplayInfo(1, 0.0, 0.0, 1470.0, 956.0, 2940, 1912, 2.0, True),
                          prefs_file=tmp_path / "prefs.json")
    ui.prefs["bar"] = bar_prefs(HOME, VF)
    ui.window, ui.panel = _Win(HOME), _Win((0.0, 0.0, 1.0, 1.0))
    ui.panel.visible = False
    ui.stats_win, ui.hud = _Win((12.0, 271.0, 340.0, 600.0)), _Win((998.0, 253.0, 460.0, 618.0))
    ui._stats_card_h, ui._hud_content_h = 420.0, 120.0
    ui._main_h = 956.0
    monkeypatch.setattr(ui, "_visible_frame", lambda: VF)
    monkeypatch.setattr(ui, "_place_panel", lambda vf=None: None)
    monkeypatch.setattr(ui, "_update_rects", lambda: None)
    placed: List[int] = []
    monkeypatch.setattr(ui, "place", lambda: (placed.append(1), ui.window.setFrame_display_(((HOME[0], HOME[1]), (HOME[2], HOME[3])), True)))
    home_q = (HOME[0], 956.0 - (HOME[1] + HOME[3]), HOME[2], HOME[3])  # Quartz (top-left) rect of the bar
    ui._ui_rects_q, ui._rect_windows = [home_q], [ui.window]

    # far from every console window: nothing moves, nothing to restore
    assert ui.dodge([(700.0, 300.0)]) is None
    assert ui.window.f == HOME and not ui._avoiding

    # a click right on the bar (Quartz y 790 = Cocoa 166): see-through for the click, then out of the way
    ui.window.makeFirstResponder_ = lambda r: logs.append(f"first-responder:{r}")
    restore = ui.dodge([(967.0, 790.0)])
    assert restore is not None and ui.window.ignores and ui.window.alpha == 0.0
    assert "first-responder:None" in logs and any("click-through" in m for m in logs)  # input box dropped, logged
    assert ui._avoiding and _rect_dist((967.0, 166.0), ui.window.f) >= 64.0
    restore()
    assert not ui.window.ignores and ui.window.alpha == 1.0

    # the agent clicks under the status panel (top left): it peeks (see-through) for a moment
    ui._ui_rects_q = []
    gen = ui._dodge_gen
    ui.dodge([(100.0, 120.0)])
    assert ui._dodge_gen == gen  # a dodge that hides nothing never cancels an earlier restore
    assert ui._peek_until.get("stats", 0.0) > 0.0 and "hud" not in ui._peek_until

    # task over: home again, targets forgotten
    ui._go_home()
    assert placed and ui.window.f == HOME and not ui._avoiding and ui._recent_pts == [] and not ui._peek_until

    # the cursor over the panel's painted card fades it; leaving brings it back (never takes clicks)
    ui._calibrating = False
    ui.AppKit = SimpleNamespace(NSEvent=SimpleNamespace(mouseLocation=lambda: SimpleNamespace(x=100.0, y=800.0)))
    ui._update_see_through(0.0)
    assert ui.stats_win.alpha == pytest.approx(ui.SEE_THROUGH_ALPHA) and ui.hud.alpha == 1.0
    ui.AppKit = SimpleNamespace(NSEvent=SimpleNamespace(mouseLocation=lambda: SimpleNamespace(x=700.0, y=500.0)))
    ui._update_see_through(0.0)
    assert ui.stats_win.alpha == 1.0
    # below the painted card (the window's transparent part) the panel stays as is
    ui.AppKit = SimpleNamespace(NSEvent=SimpleNamespace(mouseLocation=lambda: SimpleNamespace(x=100.0, y=300.0)))
    ui._update_see_through(0.0)
    assert ui.stats_win.alpha == 1.0
