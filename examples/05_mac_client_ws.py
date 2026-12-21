#!/usr/bin/env python3
"""Example 05: Lightweight zero-PyTorch macOS client connecting to a remote GPU server.

Server side (on your GPU host):
  # Option A: Native full-duplex StatefulSessionRunner (1x4 sparse M-RoPE)
  skyduplex serve --engine transformers --model Traly/OpenSkydive-Qwen3.5-4B --port 8765

  # Option B: SGLang server with MambaRadixCache + SkyDuplex WebSocket gateway
  skyduplex serve --print-sglang-cmd --model Traly/OpenSkydive-Qwen3.5-4B
  skyduplex serve --engine sglang --sglang-url http://127.0.0.1:30000 --port 8765

Mac client side (no PyTorch needed — install via `pip install -e ".[mac]"`):
  python examples/05_mac_client_ws.py --ws-url ws://127.0.0.1:8765/ws --goal "Open Notes and create a new note."
"""

from __future__ import annotations

import argparse

from skydive.mac import MacClientConfig, MacDesktopAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SkyDuplex macOS client against a remote WS server.")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8765/ws")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--goal", default="Open Safari and search for SkyDuplex.")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--execute", action="store_true", help="Dispatch real Quartz clicks/typing (default: dry-run).")
    args = parser.parse_args()

    cfg = MacClientConfig(
        backend="ws",
        ws_url=args.ws_url,
        api_key=args.api_key,
        fps=args.fps,
        dry_run=not args.execute,
    )
    MacDesktopAgent(cfg).run(goal=args.goal)


if __name__ == "__main__":
    main()
