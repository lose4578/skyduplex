"""Example 04: Custom full-duplex streaming loop with mid-stream user input and fresh-frame guard."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from PIL import Image

from skydive import SkyDuplex


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom streaming session loop over image frames.")
    parser.add_argument("--model", required=True, help="HF repo ID or local checkpoint path.")
    parser.add_argument("--frames", type=Path, nargs="+", required=True, help="Ordered frame PNG/JPEG paths.")
    parser.add_argument("--goal", default="Monitor the screen and complete the form.")
    args = parser.parse_args()

    agent = SkyDuplex.from_pretrained(args.model)
    images = [Image.open(p).convert("RGB") for p in args.frames]

    with agent.session(goal=args.goal, mode="gui") as sess:
        for idx, frame in enumerate(images):
            if idx == len(images) // 2 and len(images) > 1:
                sess.push_user_input("Actually, save as draft instead of submitting.")

            res = sess.step(frame)
            print(f"[{res.timestamp_sec:5.2f}s] mode={res.mode} text={res.text!r} kv={res.kv_len}")

            if res.action is not None:
                # Capture a fresh post-action frame (+16.7ms guard) before dispatching to the OS.
                time.sleep(0.017)
                fresh = images[min(idx + 1, len(images) - 1)]
                guard = sess.verify_and_ack(res.action, fresh)
                print(f"  -> guard: {guard.ack_text} (dispatched={guard.dispatched})")
            elif res.mode == "wait":
                print(f"  -> wait backoff: {res.next_wait_sec:.2f}s")

        print(f"Visual tokens saved: {sess.vis_tokens_saved_pct:.1f}% | compactions: {sess.compaction_count}")


if __name__ == "__main__":
    main()
