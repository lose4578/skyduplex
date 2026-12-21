"""Example 03: Closed-loop GUI agent in a built-in Playwright sandbox app."""

from __future__ import annotations

import argparse
import io

from PIL import Image
from playwright.sync_api import sync_playwright

from skydive import SkyDuplex
from skydive.cli import _execute_playwright_step
from skydive.farm.apps.server import DeterministicAppServer
from skydive.farm.tasks.templates import list_templates


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SkyDuplex in the deterministic browser sandbox.")
    parser.add_argument("--model", required=True, help="HF repo ID or local checkpoint path.")
    parser.add_argument("--app", default="file_manager", help="Sandbox app ID (e.g. file_manager, code_review).")
    parser.add_argument("--max-ticks", type=int, default=20)
    args = parser.parse_args()

    tmpl = list_templates(include_eval=True, app_id=args.app)[0]
    agent = SkyDuplex.from_pretrained(args.model)

    with DeterministicAppServer(tmpl.app_id, seed=42) as srv, sync_playwright() as pw:
        init_state = srv.get_state()
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 704})
        page.goto(srv.base_url, wait_until="domcontentloaded")

        with agent.session(goal=tmpl.goal, mode="gui") as sess:
            for tick in range(args.max_ticks):
                frame = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                res = sess.step(frame)
                print(f"[tick {tick:02d}] {res.mode:<5} {res.action_text or res.text}")
                if res.action is not None:
                    page.wait_for_timeout(17)
                    fresh = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                    if sess.verify_and_ack(res.action, fresh).dispatched:
                        _execute_playwright_step(page, res.action, 1280, 704)
                        page.wait_for_timeout(80)
                    if tmpl.verify(init_state, srv.get_state()):
                        break
        print(f"Task {tmpl.template_id}: {'PASS' if tmpl.verify(init_state, srv.get_state()) else 'FAIL'}")
        browser.close()


if __name__ == "__main__":
    main()
