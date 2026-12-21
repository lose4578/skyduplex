#!/usr/bin/env python3
"""CLI wrapper for SkyDuplex standalone HF -> GGUF + mmproj + Ollama Modelfile export."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from skydive.export_gguf import main

if __name__ == "__main__":
    raise SystemExit(main())
