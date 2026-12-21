"""Phase 1: Muze teacher executes tasks on deterministic apps -> discards video -> saves Coordinate-Agnostic IR scripts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..teacher.client import MuzeTeacherClient
from ..teacher.prompts import build_phase1_step_messages
from .apps.server import DeterministicAppServer
from .apps.ui_shared import VISIBLE_A11Y_JS
from .tasks.templates import TaskTemplate, get_template


@dataclass
class SemanticStep:
    """Coordinate-Agnostic IR step (Blueprint §1.2 & §5.2 Phase 1)."""

    step_idx: int
    action_type: str  # click | double_click | type | select | scroll | key | wait | done
    selector: str | None = None
    a11y_id: str | None = None
    role: str | None = None
    name: str | None = None
    point_norm: list[float] | None = None  # [x, y] in [0, 1]
    width: int = 1280
    height: int = 704
    text: str | None = None
    scroll_dy: int = 0
    key: str | None = None
    is_idempotent: bool = True
    state_fp_before: str = ""
    state_fp_after: str = ""
    # Flippable by SFT-v1 -> 32+32 symmetric relabeling
    use_cot: bool = True
    expected_tokens: int = 28
    # Optional API reference fallback for deterministic smoke/headless bootstrap
    api_method: str | None = None
    api_path: str | None = None
    api_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticScript:
    """Verified coordinate-agnostic semantic action script (ZERO video retained in Phase 1)."""

    script_id: str
    template_id: str
    app_id: str
    eval_only: bool
    seed: int
    goal: str
    width: int
    height: int
    checker_passed: bool
    video_discarded: bool
    steps: list[SemanticStep] = field(default_factory=list)
    initial_fingerprint: str = ""
    final_fingerprint: str = ""
    theme: str = "light"
    font_scale: float = 1.0
    teacher_model: str = ""
    created_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticScript":
        steps = [SemanticStep(**s) for s in data.get("steps", [])]
        d = {k: v for k, v in data.items() if k != "steps"}
        return cls(steps=steps, **d)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "SemanticScript":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _exec_playwright_action(page: Any, action: dict[str, Any], width: int, height: int) -> None:
    atype = action.get("action_type", "wait")
    sel = action.get("selector")
    pt = action.get("point_norm")
    text = action.get("text")
    key = action.get("key")

    if atype == "wait":
        page.wait_for_timeout(300)
        return
    if atype == "scroll":
        dy = int(action.get("scroll_dy") or 300)
        page.mouse.wheel(0, dy)
        return
    if atype == "key" and key:
        page.keyboard.press(str(key))
        return

    locator = page.locator(sel).first if sel else None
    if atype == "click":
        if locator is not None and locator.count() > 0:
            locator.click(timeout=3000)
        elif isinstance(pt, list) and len(pt) == 2:
            page.mouse.click(float(pt[0]) * width, float(pt[1]) * height)
    elif atype == "double_click":
        if locator is not None and locator.count() > 0:
            locator.dblclick(timeout=3000)
        elif isinstance(pt, list) and len(pt) == 2:
            page.mouse.dblclick(float(pt[0]) * width, float(pt[1]) * height)
    elif atype == "type":
        if locator is not None and locator.count() > 0:
            locator.fill(str(text or ""), timeout=3000)
        else:
            if isinstance(pt, list) and len(pt) == 2:
                page.mouse.click(float(pt[0]) * width, float(pt[1]) * height)
            page.keyboard.type(str(text or ""))
    elif atype == "select":
        if locator is not None and locator.count() > 0 and text is not None:
            locator.select_option(str(text), timeout=3000)


def collect_phase1_script_with_teacher(
    client: MuzeTeacherClient,
    template: TaskTemplate,
    *,
    seed: int = 42,
    script_id: str | None = None,
    theme: str = "light",
    font_scale: float = 1.0,
    width: int = 1280,
    height: int = 704,
    max_steps: int = 18,
    allow_eval_only: bool = False,
    latency_min_ms: int = 50,
    latency_max_ms: int = 250,
) -> SemanticScript | None:
    """Run Muze teacher in headless Playwright Chromium; discard video; return verified IR script or None."""
    if template.eval_only and not allow_eval_only:
        raise ValueError(f"Refusing to collect training script on eval_only template {template.template_id!r}")

    from playwright.sync_api import sync_playwright  # deferred import for CPU-only test envs

    sid = script_id or f"{template.template_id}_s{seed}"
    steps: list[SemanticStep] = []
    history: list[dict[str, Any]] = []

    with DeterministicAppServer(
        template.app_id,
        seed=seed,
        theme=theme,
        font_scale=font_scale,
        latency_min_ms=latency_min_ms,
        latency_max_ms=latency_max_ms,
    ) as srv:
        init_state = srv.get_state()
        init_fp = srv.get_fingerprint()
        with sync_playwright() as p:
            exe_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH") or None
            browser = p.chromium.launch(
                headless=True,
                executable_path=exe_path,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            context = browser.new_context(viewport={"width": width, "height": height})
            page = context.new_page()
            # Strictly block any accidental non-local requests.
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(srv.base_url) or route.request.url.startswith("data:") else route.abort())
            page.goto(srv.base_url, wait_until="domcontentloaded")
            page.wait_for_timeout(600)

            for step_idx in range(max_steps):
                # Capture transient screenshot in memory only (DISCARDED immediately after step!).
                png_bytes = page.screenshot(type="png")
                visible_els = page.evaluate(VISIBLE_A11Y_JS)
                fp_before = srv.get_fingerprint()

                msgs = build_phase1_step_messages(
                    screenshot_png=png_bytes,
                    visible_elements=visible_els,
                    goal=template.goal,
                    history=history,
                    width=width,
                    height=height,
                )
                act, _ = client.chat_json_sync(msgs, cache_namespace="phase1_script", max_tokens=512)
                atype = str(act.get("action_type") or "wait")
                if atype == "done":
                    break

                try:
                    _exec_playwright_action(page, act, width, height)
                    page.wait_for_timeout(220)
                except Exception as exc:
                    history.append({"step": step_idx, "action": atype, "error": str(exc)[:120]})
                    continue

                fp_after = srv.get_fingerprint()
                step = SemanticStep(
                    step_idx=step_idx,
                    action_type=atype,
                    selector=act.get("selector"),
                    a11y_id=act.get("a11y_id"),
                    role=act.get("role"),
                    name=act.get("name"),
                    point_norm=act.get("point_norm"),
                    width=width,
                    height=height,
                    text=act.get("text"),
                    scroll_dy=int(act.get("scroll_dy") or 0),
                    key=act.get("key"),
                    is_idempotent=bool(act.get("is_idempotent", not template.is_non_idempotent)),
                    state_fp_before=fp_before,
                    state_fp_after=fp_after,
                    use_cot=bool(template.is_non_idempotent or step_idx == 0),
                    expected_tokens=28 if atype != "type" else 34,
                )
                steps.append(step)
                history.append({"step": step_idx, "action": atype, "selector": step.selector, "text": step.text})

                # Early exit as soon as checker passes
                if template.verify(init_state, srv.get_state()):
                    break

            browser.close()

        fin_state = srv.get_state()
        fin_fp = srv.get_fingerprint()
        passed = template.verify(init_state, fin_state)

    if not passed:
        return None
    return SemanticScript(
        script_id=sid,
        template_id=template.template_id,
        app_id=template.app_id,
        eval_only=template.eval_only,
        seed=seed,
        goal=template.goal,
        width=width,
        height=height,
        checker_passed=True,
        video_discarded=True,  # Video/frames never written to disk in Phase 1!
        steps=steps,
        initial_fingerprint=init_fp,
        final_fingerprint=fin_fp,
        theme=theme,
        font_scale=font_scale,
        teacher_model=client.model,
    )


def build_reference_script(
    template: TaskTemplate,
    *,
    seed: int = 42,
    script_id: str | None = None,
    theme: str = "light",
    font_scale: float = 1.0,
    width: int = 1280,
    height: int = 704,
) -> SemanticScript:
    """Create a deterministic verified IR script directly from template reference actions (zero API cost)."""
    srv = DeterministicAppServer(template.app_id, seed=seed, simulate_latency=False)
    init_state = srv.get_state()
    init_fp = srv.get_fingerprint()
    steps: list[SemanticStep] = []
    for i, ra in enumerate(template.reference_actions):
        fp_b = srv.get_fingerprint()
        code, _ = srv.api_call(ra.method, ra.path, ra.body)
        if not (200 <= code < 300):
            raise RuntimeError(f"Reference action failed for {template.template_id}: {ra.method} {ra.path} -> {code}")
        fp_a = srv.get_fingerprint()
        steps.append(
            SemanticStep(
                step_idx=i,
                action_type="click" if ra.ui_selector else "api",
                selector=ra.ui_selector,
                point_norm=[0.5, 0.5],
                width=width,
                height=height,
                text=ra.text,
                is_idempotent=ra.is_idempotent,
                state_fp_before=fp_b,
                state_fp_after=fp_a,
                use_cot=template.is_non_idempotent,
                expected_tokens=42 if template.is_non_idempotent else 18,
                api_method=ra.method,
                api_path=ra.path,
                api_body=dict(ra.body),
            )
        )
    fin_state = srv.get_state()
    if not template.verify(init_state, fin_state):
        raise RuntimeError(f"Template {template.template_id} reference replay failed checker!")
    return SemanticScript(
        script_id=script_id or f"{template.template_id}_ref_s{seed}",
        template_id=template.template_id,
        app_id=template.app_id,
        eval_only=template.eval_only,
        seed=seed,
        goal=template.goal,
        width=width,
        height=height,
        checker_passed=True,
        video_discarded=True,
        steps=steps,
        initial_fingerprint=init_fp,
        final_fingerprint=srv.get_fingerprint(),
        theme=theme,
        font_scale=font_scale,
        teacher_model="reference_bootstrap",
    )


def save_script_jsonl(scripts: list[SemanticScript], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for s in scripts:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    return p


def load_script_jsonl(path: str | Path) -> list[SemanticScript]:
    out: list[SemanticScript] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(SemanticScript.from_dict(json.loads(line)))
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate verified reference IR scripts for Phase 2 calibration.")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    from .tasks.templates import TRAIN_TEMPLATES

    scripts = [build_reference_script(t, seed=args.seed) for t in TRAIN_TEMPLATES[: args.limit]]
    save_script_jsonl(scripts, args.out)
    print(f"Saved {len(scripts)} verified IR scripts to {args.out}")
