"""Live telemetry of the overlay console's status panel (pure Python), plus an offscreen AppKit
smoke test of the panel painter on macOS (no window is shown, no model is loaded)."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from skydive.mac.console_stats import (
    LiveStats,
    fmt_elapsed,
    fmt_ms,
    fmt_tokens,
    guard_chip,
    latency_parts,
    parse_live,
    vision_label,
)


# ---------------------------------------------------------------------------
# parse_live
# ---------------------------------------------------------------------------


def test_parse_live_partial_think() -> None:
    assert parse_live("") == {"think": "", "say": "", "act": "", "phase": ""}
    got = parse_live("<think>The Wi-Fi toggle is in the ri")
    assert got == {"think": "The Wi-Fi toggle is in the ri", "say": "", "act": "", "phase": "thinking"}
    # an unfinished think swallows anything that looks like a tag after it
    assert parse_live("<think>maybe <|say|>")["say"] == ""


def test_parse_live_closed_think_and_partial_say() -> None:
    got = parse_live("<think> open settings </think><|say|>Opening the Sett")
    assert got == {"think": "open settings", "say": "Opening the Sett", "act": "", "phase": "saying"}
    done = parse_live("<think>x</think><|say|>Done.<|/say|>")
    assert done["say"] == "Done." and done["phase"] == ""
    # the opening <think> may be part of the prompt: only the closing tag is decoded
    assert parse_live("plan first</think><|say|>hi")["think"] == "plan first"


def test_parse_live_act_and_wait() -> None:
    got = parse_live("<think>click it</think><|act|>click(980, 41")
    assert got["act"] == "click(980, 41" and got["phase"] == "acting" and got["think"] == "click it"
    closed = parse_live("<think>t</think><|act|>click(1, 2)<|/act|>")
    assert closed["act"] == "click(1, 2)" and closed["phase"] == ""
    assert parse_live("<think>nothing yet</think><|wait|>")["phase"] == "waiting"
    assert parse_live("<|wait|>")["phase"] == "waiting"
    assert parse_live("<think>done thinking</think>")["phase"] == "thinking"


# ---------------------------------------------------------------------------
# LiveStats
# ---------------------------------------------------------------------------


def _rec(tick: int, mode: str = "act", **kw: Any) -> Dict[str, Any]:
    return {"tick": tick, "mode": mode, "kv_len": 1000 + tick, "decode_ms": 1400.0, **kw}


def test_live_stats_tokens_then_tick_resets_decoding() -> None:
    st = LiveStats()
    st.reset(3)
    st.set_limits(16384, 12288, 15564)
    v0 = st.version
    st.on_token("<think>look at")
    st.on_token(" the dialog")
    snap = st.snapshot()
    assert snap["decoding"] and snap["live"]["think"] == "look at the dialog" and snap["live"]["phase"] == "thinking"
    assert snap["decode_s"] >= 0.0 and st.version > v0
    assert (snap["task"], snap["ctx"], snap["soft"], snap["hard"]) == (3, 16384, 12288, 15564)

    st.on_tick(_rec(1, raw_text="<think>look at the dialog</think><|act|>click(980, 410)<|/act|>",
                    action_text="click(980, 410)", guard_status="dispatched"),
               timings={"capture_ms": 40.0, "step_ms": 2100.0, "guard_ms": 100.0, "dispatch_ms": 30.0, "total_ms": 2270.0},
               vis_fed=864, vis_dense=864, flush_ms=900.0, grid=(24, 36))
    snap = st.snapshot()
    assert not snap["decoding"] and snap["decode_s"] == 0.0 and snap["live"]["phase"] == ""
    assert snap["tick"] == 1 and snap["mode"] == "act" and snap["kv"] == 1001
    assert snap["last_think"] == "look at the dialog"  # from raw_text when the record has no think
    assert snap["last_act"] == "click(980, 410)" and snap["last_guard"] == "dispatched"
    assert (snap["vis_fed"], snap["vis_dense"], snap["grid"]) == (864, 864, (24, 36))
    assert snap["timings"]["decode_ms"] == 1400.0 and snap["timings"]["flush_ms"] == 900.0
    assert snap["counts"] == {"act": 1}
    smp = snap["samples"][-1]
    assert smp.total_ms == pytest.approx(2270.0 + 900.0) and smp.decode_ms == 1400.0

    # the next turn's first token starts a fresh live buffer
    st.on_token("<|say|>Hi")
    assert st.snapshot()["live"] == {"think": "", "say": "Hi", "act": "", "phase": "saying"}


def test_live_stats_say_wait_and_compactions() -> None:
    st = LiveStats()
    st.on_tick(_rec(1, "say", text="Opening   Notes"), compaction_ms=0.0)
    st.on_tick(_rec(2, "wait", compacted=True), compaction_ms=1223.0)
    st.on_tick(_rec(3, "wait"))
    st.on_tick(_rec(4, "act", compacted=True, action_text="type(\"x\")", guard_status="rejected: target_changed"), compaction_ms=800.0)
    snap = st.snapshot()
    assert snap["last_say"] == "Opening Notes"
    assert snap["compactions"] == 2 and snap["last_compaction_ms"] == 800.0
    assert snap["counts"] == {"say": 1, "wait": 2, "act": 1}
    assert snap["last_guard"] == "rejected: target_changed"
    assert snap["elapsed_s"] >= 0.0  # started on the first tick even without reset()
    # vision / grid keep their last known value when a tick does not report them
    st.on_tick(_rec(5, "act"), vis_fed=120, vis_dense=864, grid=(24, 36))
    st.on_tick(_rec(6, "wait"))
    snap = st.snapshot()
    assert (snap["vis_fed"], snap["vis_dense"], snap["grid"]) == (120, 864, (24, 36))


def test_live_stats_samples_are_bounded_and_reset_clears() -> None:
    st = LiveStats(history_len=5)
    for i in range(1, 9):  # no reset() first: the bound holds from construction
        st.on_tick(_rec(i, compacted=(i == 2)))
    assert [s.tick for s in st.snapshot()["samples"]] == [4, 5, 6, 7, 8]
    st.on_token("<think>half")
    st.reset(2)
    snap = st.snapshot()
    assert snap["task"] == 2 and snap["tick"] is None and snap["samples"] == [] and snap["counts"] == {}
    assert snap["compactions"] == 0 and snap["last_act"] == "" and not snap["decoding"]
    for i in range(1, 9):
        st.on_tick(_rec(i))
    assert len(st.snapshot()["samples"]) == 5


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def test_latency_parts() -> None:
    t = {"capture_ms": 40.0, "step_ms": 2100.0, "decode_ms": 1400.0, "guard_ms": 100.0, "dispatch_ms": 30.0, "flush_ms": 900.0}
    assert latency_parts(t) == [("Capture", 40.0), ("Vision + prefill", 700.0), ("Decode", 1400.0), ("Guard", 100.0),
                                ("Dispatch", 30.0), ("Ack encode", 900.0)]
    # a wait tick: no guard / dispatch / flush; decode never makes prefill negative
    assert latency_parts({"capture_ms": 35.0, "step_ms": 500.0, "decode_ms": 600.0, "flush_ms": 0.0}) == [
        ("Capture", 35.0), ("Vision + prefill", 0.0), ("Decode", 600.0)]
    assert latency_parts({}) == [("Capture", 0.0), ("Vision + prefill", 0.0), ("Decode", 0.0)]


def test_vision_label() -> None:
    assert vision_label(864, 864) == "keyframe"
    assert vision_label(120, 864) == "sparse"
    assert vision_label(0, 864) == "skipped"
    assert vision_label(0, 0) == "skipped"
    assert vision_label(50, 0) == "sparse"


def test_guard_chip_covers_real_statuses() -> None:
    assert guard_chip("dispatched") == ("Guard passed", "ok")
    assert guard_chip("rejected: target_changed")[1] == "held"
    assert guard_chip("rejected_target_changed")[1] == "held"
    assert guard_chip("rejected: user_input_pending")[1] == "held"
    assert guard_chip("declined_risky")[1] == "bad" and guard_chip("refuse")[1] == "bad"
    assert guard_chip("terminate")[1] == "ok"
    assert guard_chip("zoom_depth_limit")[1] == "held" and guard_chip("invalid_zoom_bbox")[1] == "held"
    assert guard_chip("") == ("", "muted") and guard_chip(None) == ("", "muted")  # type: ignore[arg-type]
    assert guard_chip("rejected: something_new") == ("rejected: something_new", "bad")
    assert guard_chip("zoom_ready")[0] == "Zoom"


def test_fmt_helpers() -> None:
    assert [fmt_tokens(n) for n in (0, 864, 1000, 12300, 12900, 16384, 100500)] == ["0", "864", "1k", "12.3k", "12.9k", "16.4k", "100k"]
    assert fmt_tokens(None) == "0"  # type: ignore[arg-type]
    assert [fmt_ms(v) for v in (0, 40, 999.4, 1000, 1223, 3170)] == ["0 ms", "40 ms", "999 ms", "1.00 s", "1.22 s", "3.17 s"]
    assert [fmt_elapsed(v) for v in (-3, 0, 42.9, 60, 187, 3729)] == ["0 s", "0 s", "42 s", "1:00", "3:07", "1:02:09"]


# ---------------------------------------------------------------------------
# offscreen AppKit smoke test: the painter runs into a bitmap, no window is created
# ---------------------------------------------------------------------------


def test_stats_region_is_probed() -> None:
    from skydive.mac.console_overlay import OverlayConsoleUI

    assert "console-stats" in OverlayConsoleUI.REGION_NAMES


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit")
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_paint_stats_offscreen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, theme: str) -> None:
    AppKit = pytest.importorskip("AppKit")
    from skydive.mac import i18n
    from skydive.mac.console_overlay import OverlayConsoleUI
    from skydive.mac.console_ui import ink_theme, set_ink_theme
    from skydive.mac.permissions import DisplayInfo

    monkeypatch.setenv("SKYDUPLEX_INPUT_HISTORY", str(tmp_path / "history.json"))
    AppKit.NSApplication.sharedApplication()
    prev_theme, prev_lang = ink_theme(), i18n.get_lang()
    set_ink_theme(theme)
    i18n.set_lang("en")
    try:
        core = SimpleNamespace(controller=SimpleNamespace(dry_run=False), running=True, state="running", goal="", current_run_dir=None)
        ui = OverlayConsoleUI(core, target_display=DisplayInfo(1, 0.0, 0.0, 1470.0, 956.0, 2940, 1912, 2.0, True),
                              prefs_file=tmp_path / "prefs.json")
        assert ui.show_stats and ui.stats_win is None  # nothing built: no window exists
        ui._orb = "thinking"
        view = ui.c["Painter"].alloc().initWithFrame_(((0.0, 0.0), (340.0, 600.0)))
        errors: List[BaseException] = []

        def painter(v: Any, r: Any) -> None:
            try:
                ui._paint_stats(v, r)
            except BaseException as exc:  # the view swallows draw errors; surface them here
                errors.append(exc)

        view.painter = painter

        def paint() -> Any:
            rep = view.bitmapImageRepForCachingDisplayInRect_(view.bounds())
            view.cacheDisplayInRect_toBitmapImageRep_(view.bounds(), rep)
            assert not errors, errors
            return rep

        paint()  # idle, before any session
        st = ui.stats
        st.reset(1)
        st.set_limits(16384, 12288, 15564)
        for i in range(1, 31):
            mode = ("act", "say", "wait", "zoom")[i % 4]
            st.on_tick({"tick": i, "mode": mode, "kv_len": 4000 + 300 * i, "decode_ms": 1400.0, "compacted": i in (10, 20),
                        "action_text": "click(980, 410)" if mode == "act" else None,
                        "guard_status": "dispatched" if mode == "act" else None, "think": "check the dialog"},
                       timings={"capture_ms": 40.0, "step_ms": 2100.0, "guard_ms": 100.0, "dispatch_ms": 30.0, "total_ms": 2270.0},
                       vis_fed=864, vis_dense=864, compaction_ms=1223.0, flush_ms=900.0, grid=(24, 36))
        paint()  # mid-task
        st.on_token("<think>" + "用户想要打开 Wi-Fi 设置。I should click the Apple menu first, then System Settings. " * 12)
        rep = paint()  # long streaming thought: tail-fitted into the card
        # the card was painted (not just cleared): some pixel near the top-left is opaque
        assert any(rep.colorAtX_y_(x, 40).alphaComponent() > 0.5 for x in range(20, 120))
        body, h = ui._fit_tail("word " * 400, ui.c["sf"](12.0), ui.c["white"](0.8), 312.0, 60.0)
        assert h <= 60.0 and str(body.string()).startswith("…")
    finally:
        set_ink_theme(prev_theme)
        i18n.set_lang(prev_lang)
