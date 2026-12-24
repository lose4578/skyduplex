"""Settings window page model: sections, per-backend fields, badges, zh coverage (headless),
plus an offscreen AppKit smoke test (never shown, never key) on macOS."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sys
from typing import Any, Iterator, List

import pytest

from skydive.mac import i18n
from skydive.mac import console_settings as cs
from skydive.mac import console_config as cc
from skydive.mac.console_config import FIELDS, defaults, normalise
from skydive.mac.console_health import HealthItem, health_report


@pytest.fixture
def zh() -> Iterator[None]:
    prev = i18n.get_lang()
    i18n.set_lang("zh")
    yield
    i18n.set_lang(prev)


@pytest.fixture
def en() -> Iterator[None]:
    prev = i18n.get_lang()
    i18n.set_lang("en")
    yield
    i18n.set_lang(prev)


def test_every_field_is_on_exactly_one_page() -> None:
    ids = [s.id for s in cs.SECTIONS]
    assert len(ids) == len(set(ids)) and set(cs.PAGE_GROUPS) == set(ids)
    placed = Counter(k for groups in cs.PAGE_GROUPS.values() for _t, keys in groups for k in keys)
    assert set(placed) == {f.key for f in FIELDS} and max(placed.values()) == 1
    for f in FIELDS:
        assert f.section in ids, f.key
        assert f in cs.section_fields(f.section), f.key
        assert all(f not in cs.section_fields(s) for s in ids if s != f.section), f.key


def _model(values: dict) -> List[str]:
    return cs.visible_keys("model", normalise({**defaults(), **values}))


def test_model_page_shows_only_what_the_backend_needs() -> None:
    assert _model({"backend": "llamacpp"}) == ["backend", "gguf", "mmproj"]
    assert _model({"backend": "gguf", "llama_url": "http://127.0.0.1:8080"}) == ["backend", "llama_url"]
    assert _model({"backend": "gguf", "llama_url": ""}) == ["backend", "llama_url", "gguf", "mmproj"]  # server started from files
    assert _model({"backend": "local"}) == ["backend", "model"]
    assert _model({"backend": "ws"}) == ["backend"]
    assert [b[0] for b in cs.BACKENDS] == [v for v, _ in next(f for f in FIELDS if f.key == "backend").choices]


def test_countdown_seconds_only_with_countdown() -> None:
    assert "confirm_seconds" in cs.visible_keys("safety", normalise({"confirm_mode": "countdown"}))
    for mode in ("off", "each"):
        assert "confirm_seconds" not in cs.visible_keys("safety", normalise({"confirm_mode": mode}))


class _Perm:
    screen_recording, accessibility, input_monitoring = True, False, None


def test_badges_summary_and_readiness(tmp_path: Path, en: None) -> None:
    g = tmp_path / "m.gguf"
    g.write_bytes(b"x")
    items = health_report({"backend": "llamacpp", "gguf": str(g), "mmproj": ""}, checker=lambda prompt=False: _Perm(), app="Terminal")
    # accessibility not granted (input monitoring unknown is not a problem) + mmproj not set
    assert cs.section_badges(items) == {"permissions": 1, "model": 1}
    assert cs.first_problem_section(items) == "model"
    assert cs.summary_text(items) == "2 items need attention"
    ok, title, detail, target = cs.readiness(items)
    assert not ok and target == "model" and title == "2 items need attention"
    assert "Accessibility: Not granted" in detail and "mmproj: Not set" in detail

    only_perm = [i for i in items if i.key != "mmproj"]
    assert cs.section_badges(only_perm) == {"permissions": 1}
    assert cs.first_problem_section(only_perm) == "permissions" and cs.summary_text(only_perm) == "1 item needs attention"

    good = [HealthItem("screen_recording", "Screen Recording", True), HealthItem("gguf", "GGUF model", True, "1.0 GB")]
    assert cs.section_badges(good) == {} and cs.first_problem_section(good) is None
    assert cs.summary_text(good) == "All set" and cs.readiness(good)[0] is True and cs.readiness(good)[3] is None


def test_path_state_and_parts(tmp_path: Path) -> None:
    by = {f.key: f for f in FIELDS}
    g = tmp_path / "w.gguf"
    g.write_bytes(b"x")
    assert cs.path_state(by["gguf"], "") == "empty"
    assert cs.path_state(by["gguf"], str(g)) == "ok"
    assert cs.path_state(by["gguf"], str(tmp_path / "nope.gguf")) == "missing"
    assert cs.path_state(by["gguf"], str(tmp_path)) == "missing"  # a dir is not a file
    assert cs.path_state(by["model"], "org/some-model") == "repo"
    assert cs.path_state(by["runs_dir"], str(tmp_path / "later")) == "new"
    assert cs.path_state(by["runs_dir"], str(tmp_path)) == "ok"
    name, parent = cs.path_parts(str(Path.home() / "models" / "a.gguf"))
    assert name == "a.gguf" and parent == "~/models"
    assert cs.path_parts("") == ("", "")


def test_settings_strings_have_chinese(zh: None) -> None:
    items = health_report({"backend": "ws"}, checker=lambda prompt=False: _Perm(), app="SkyDuplex")
    detail = next(i.detail for i in items if i.key == "accessibility")
    assert "重新添加" in i18n.tr(detail) and "SkyDuplex.app" in i18n.tr(detail)
    whitelist = {"中文", "English"}
    missing = sorted({s for s in cs.page_strings()
                      if s not in whitelist and re.search(r"[A-Za-z]{2}", s) and i18n.tr(s) == s})
    assert missing == []
    # runtime sentences
    many = [HealthItem("accessibility", "Accessibility", False), HealthItem("mmproj", "mmproj", False, "Not set"),
            HealthItem("gguf", "GGUF model", False, "File not found")]
    assert i18n.tr(cs.summary_text(many)) == "3 项需要处理"
    assert i18n.tr(cs.summary_text(many[:1])) == "1 项需要处理"
    assert i18n.tr(cs.summary_text([])) == "一切就绪"
    ok, title, detail, _t = cs.readiness(many)
    assert title == "3 项需要处理" and "辅助功能：未授权" in detail and "mmproj 视觉投影：未设置" in detail
    assert cs.readiness([])[1] == "一切就绪"
    for s in ("Applies after restart", "Fix…", "Show", "Open folder", "Re-check", "Launch", "Save", "Cancel", "Restart now",
              "Not set — choose a file", "Not set — choose a folder", "Saved.", "Saved. Some changes apply after a restart.",
              "Show the environment check", "Go to the first item that needs attention", "Granted", "Not granted", "Unknown"):
        assert i18n.tr(s) != s, s


def test_section_titles_match_the_brief(zh: None) -> None:
    assert [i18n.tr(s.title) for s in cs.SECTIONS] == ["常用", "模型", "安全", "快捷键与通知", "录制", "权限与环境"]


# ---------------------------------------------------------------------------
# offscreen AppKit smoke test: the window is built but never ordered front / made key
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit")
def test_window_builds_offscreen_and_keeps_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, en: None) -> None:
    AppKit = pytest.importorskip("AppKit")
    monkeypatch.setenv("SKYDUPLEX_CONSOLE_CONFIG", str(tmp_path / "console.json"))
    AppKit.NSApplication.sharedApplication()
    saved: List[Any] = []
    g = tmp_path / "w.gguf"
    g.write_bytes(b"x")
    start = {"backend": "llamacpp", "gguf": str(g), "mmproj": "", "ui": "auto"}
    items = [HealthItem("accessibility", "Accessibility", False, "", "x"), HealthItem("screen_recording", "Screen Recording", True)]
    w = cs.SettingsWindow(start, mode="running", on_save=saved.append, health=lambda v: items + [
        HealthItem("mmproj", "mmproj", False, "Not set")] if v["backend"] == "llamacpp" and not v["mmproj"] else items)
    w.build(appearance="dark")
    try:
        assert not w.window.isVisible() and not w.window.isKeyWindow()
        for s in cs.SECTIONS:
            w.select(s.id)
            assert w.section == s.id
            assert set(w.controls) == {k for k in cs.visible_keys(s.id, w.values)
                                       if next(f for f in FIELDS if f.key == k).kind not in ("path", "dir") and k != "backend"}
        w.select("permissions")
        assert w._health_items[0].ok is False
        items[0] = HealthItem("accessibility", "Accessibility", True)
        w.target.windowDidBecomeKey_(None)
        assert w._health_items[0].ok is True
        w.select("general")
        hint = w.controls["task_hint"]
        assert hint.stringValue() == cc.DEFAULT_TASK_HINT and hint.cell().wraps()
        hint.setStringValue_("")  # cleared in the form = off
        w._on_text(hint, final=True)
        w.select("model")
        w._on_radio(type("S", (), {"tag": lambda self: 2 * 10 + 1})())  # llama-server
        assert w.values["backend"] == "gguf" and "llama_url" in w.controls
        w._set("ui", "overlay")
        assert "ui" in cs.restart_needed(w.running, w.read())
        w._on_save()
        assert saved and saved[-1]["ui"] == "overlay" and saved[-1]["gguf"] == str(g)  # hidden fields keep their values
        assert saved[-1]["task_hint"] == ""
        assert w._status_text == "Saved. Some changes apply after a restart."
        assert not w.window.isVisible()
    finally:
        w.close()
