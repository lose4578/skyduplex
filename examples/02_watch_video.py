"""Example 02: Proactively watch a video stream and speak only when relevant."""

from __future__ import annotations

import argparse
from pathlib import Path

from skydive import SkyDuplex


def main() -> None:
    parser = argparse.ArgumentParser(description="Proactive video monitoring with SkyDuplex.")
    parser.add_argument("--model", required=True, help="HF repo ID or local checkpoint path.")
    parser.add_argument("--video", type=Path, required=True, help="Path to an MP4/video file.")
    parser.add_argument("--prompt", default="Notify me whenever a key event happens.")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-duration", type=float, default=None)
    args = parser.parse_args()

    agent = SkyDuplex.from_pretrained(args.model)
    tot_fed, tot_dense, frames = 0, 0, 0

    for ev in agent.watch_video(
        args.video,
        prompt=args.prompt,
        fps=args.fps,
        max_duration_s=args.max_duration,
    ):
        frames += 1
        tot_fed += ev.vis_tokens_fed
        tot_dense += ev.vis_tokens_dense
        if ev.mode == "say" and ev.text:
            print(f"[{ev.timestamp_s:6.1f}s] {ev.text}", flush=True)

    saved = (1.0 - tot_fed / float(tot_dense)) * 100.0 if tot_dense else 0.0
    print(f"\nWatched {frames} frames | visual tokens saved: {saved:.1f}% ({tot_fed}/{tot_dense})")


if __name__ == "__main__":
    main()
