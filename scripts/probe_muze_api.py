#!/usr/bin/env python3
"""Probe the Muze OpenAI-compatible API endpoint using credentials in .env.local.

NEVER prints or logs API keys. Checks:
1. Exact endpoint URL (/v1/chat/completions vs /chat/completions)
2. Whether MUZE_API_KEY_1 and MUZE_API_KEY_2 both authenticate
3. Exact model / reasoning_effort parameter format
4. Text + tiny 64x64 PNG vision request support
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from PIL import Image


def load_env_local(repo_root: Path) -> dict[str, str]:
    env_path = repo_root / ".env.local"
    out: dict[str, str] = {}
    if not env_path.exists():
        return out
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def make_tiny_png_data_url() -> str:
    img = Image.new("RGB", (64, 64), color=(220, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def probe_url(
    base_url: str,
    api_key: str,
    path_suffix: str,
    payload: dict[str, Any],
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path_suffix
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(url, headers=headers, json=payload)
        summary: dict[str, Any] = {
            "url": url,
            "status_code": resp.status_code,
        }
        if resp.status_code == 200:
            data = resp.json()
            msg = data.get("choices", [{}])[0].get("message", {})
            content = msg.get("content", "")
            summary["ok"] = True
            summary["model_echo"] = data.get("model")
            summary["content_preview"] = str(content)[:120]
            summary["usage"] = data.get("usage")
        else:
            summary["ok"] = False
            # Redact anything resembling a bearer token/key just in case
            body = resp.text[:240].replace(api_key, "<REDACTED>")
            summary["error_preview"] = body
        return summary
    except Exception as exc:
        return {
            "url": url,
            "ok": False,
            "exception": f"{type(exc).__name__}: {str(exc)[:180]}",
        }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    env = {**load_env_local(repo_root), **os.environ}
    base_url = (
        env.get("MUZE_BASE_URL")
        or env.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    model = env.get("MUZE_MODEL", "gpt-4o").strip()
    reasoning = env.get("MUZE_REASONING_EFFORT", "medium").strip()

    keys: list[tuple[str, str]] = []
    for name in ("MUZE_API_KEY_1", "MUZE_API_KEY_2"):
        val = env.get(name, "").strip()
        if val:
            keys.append((name, val))
    if not keys and env.get("MUZE_API_KEYS"):
        for idx, k in enumerate(env["MUZE_API_KEYS"].split(","), 1):
            k = k.strip()
            if k:
                keys.append((f"MUZE_API_KEYS[{idx}]", k))
    if not keys:
        for name in ("MUZE_API_KEY", "OPENAI_API_KEY"):
            val = env.get(name, "").strip()
            if val:
                keys.append((name, val))
                break

    if not base_url or not keys:
        print(json.dumps({"error": "Missing API keys (MUZE_API_KEYS / MUZE_API_KEY / OPENAI_API_KEY) in .env.local or env"}))
        return 1

    print(f"Probe context: base_url={base_url} model={model!r} reasoning={reasoning!r} keys={[n for n, _ in keys]}")

    # 1. Endpoint format probe with key 1
    k1_name, k1_val = keys[0]
    text_payload_re = {
        "model": model,
        "reasoning_effort": reasoning,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
    }
    text_payload_plain = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
    }
    text_payload_combined = {
        "model": f"{model} {reasoning}",
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
    }

    suffixes = (
        ["/chat/completions"]
        if base_url.rstrip("/").endswith("/v1")
        else ["/chat/completions", "/v1/chat/completions"]
    )
    results: dict[str, Any] = {"endpoint_probes": {}, "key_probes": {}, "vision_probe": None}

    working_suffix = None
    working_payload_kind = None
    for suffix in suffixes:
        r = probe_url(base_url, k1_val, suffix, text_payload_re)
        results["endpoint_probes"][f"{suffix} [reasoning_effort]"] = r
        if r.get("ok") and working_suffix is None:
            working_suffix = suffix
            working_payload_kind = "reasoning_effort"
            break
        r_plain = probe_url(base_url, k1_val, suffix, text_payload_plain)
        results["endpoint_probes"][f"{suffix} [plain]"] = r_plain
        if r_plain.get("ok") and working_suffix is None:
            working_suffix = suffix
            working_payload_kind = "plain"
            break
        r_comb = probe_url(base_url, k1_val, suffix, text_payload_combined)
        results["endpoint_probes"][f"{suffix} [combined_model]"] = r_comb
        if r_comb.get("ok") and working_suffix is None:
            working_suffix = suffix
            working_payload_kind = "combined_model"
            break

    # 2. Check all keys against working endpoint
    if working_suffix:
        base_payload = (
            text_payload_re
            if working_payload_kind == "reasoning_effort"
            else text_payload_plain
            if working_payload_kind == "plain"
            else text_payload_combined
        )
        for kname, kval in keys:
            results["key_probes"][kname] = probe_url(base_url, kval, working_suffix, base_payload)

        # 3. Vision probe (64x64 red PNG)
        img_url = make_tiny_png_data_url()
        vision_payload: dict[str, Any] = {
            "model": f"{model} {reasoning}" if working_payload_kind == "combined_model" else model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What single primary color is this image? One word."},
                        {"type": "image_url", "image_url": {"url": img_url}},
                    ],
                }
            ],
            "max_tokens": 16,
        }
        if working_payload_kind == "reasoning_effort":
            vision_payload["reasoning_effort"] = reasoning
        results["vision_probe"] = probe_url(base_url, k1_val, working_suffix, vision_payload)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if working_suffix else 2


if __name__ == "__main__":
    raise SystemExit(main())
