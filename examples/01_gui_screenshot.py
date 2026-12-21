"""Example 01: Predict a GUI action on a single screenshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from skydive import SkyDuplex


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-screenshot GUI step with SkyDuplex.")
    parser.add_argument("--model", required=True, help="HF repo ID or local checkpoint path.")
    parser.add_argument("--image", type=Path, required=True, help="Path to a desktop screenshot.")
    parser.add_argument("--goal", required=True, help="Task instruction (e.g. 'Click Save').")
    parser.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default=None)
    args = parser.parse_args()

    agent = SkyDuplex.from_pretrained(args.model, reasoning_effort=args.effort)
    res = agent.step_image(args.image, goal=args.goal)

    print(f"Mode      : {res.mode} ({res.stop_reason})")
    if res.think:
        print(f"Think     : {res.think}")
    if res.action is not None:
        print(f"Action    : {res.action_text}")
        if res.action.has_point:
            print(f"Coords    : ({res.action.x:.3f}, {res.action.y:.3f})")
    elif res.text:
        print(f"Response  : {res.text}")
    print(f"Latency   : {res.decode_ms:.1f} ms | KV len: {res.kv_len}")


if __name__ == "__main__":
    main()
