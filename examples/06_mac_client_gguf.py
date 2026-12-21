#!/usr/bin/env python3
"""Example 06: Local Apple Silicon macOS agent powered by llama.cpp (GGUF + mmproj) or Ollama.

Prerequisites on macOS (zero PyTorch required — install client via `pip install -e ".[mac]"`):
  brew install llama.cpp

Run with auto-managed llama-server (Metal GPU offload):
  python examples/06_mac_client_gguf.py \\
    --gguf ./OpenSkydive-Qwen3.5-4B-Q4_K_M.gguf \\
    --mmproj ./mmproj-F16.gguf \\
    --goal "Open System Settings and check Displays."

Or connect to an already-running llama-server (`--llama-url http://127.0.0.1:8080`) or Ollama (`--ollama-model skyduplex`).
"""

from __future__ import annotations

import argparse

from skydive.mac import MacClientConfig, MacDesktopAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SkyDuplex macOS client locally with GGUF/llama.cpp or Ollama.")
    parser.add_argument("--gguf", default=None, help="Path to quantized main GGUF model.")
    parser.add_argument("--mmproj", default=None, help="Path to mmproj vision projector GGUF.")
    parser.add_argument("--llama-url", default=None, help="Existing llama-server URL (skips auto-launch).")
    parser.add_argument("--ollama-model", default=None, help="Use Ollama backend with this model name.")
    parser.add_argument("--goal", default="Open Calculator and compute 42 * 17.")
    parser.add_argument("--fps", type=float, default=1.5)
    parser.add_argument("--execute", action="store_true", help="Dispatch real Quartz clicks/typing (default: dry-run).")
    args = parser.parse_args()

    use_ollama = bool(args.ollama_model)
    cfg = MacClientConfig(
        backend="ollama" if use_ollama else "gguf",
        gguf_provider="ollama" if use_ollama else "llama_cpp",
        gguf_path=args.gguf,
        mmproj_path=args.mmproj,
        llama_url=args.llama_url,
        ollama_model=args.ollama_model or "skyduplex",
        fps=args.fps,
        dry_run=not args.execute,
    )
    MacDesktopAgent(cfg).run(goal=args.goal)


if __name__ == "__main__":
    main()
