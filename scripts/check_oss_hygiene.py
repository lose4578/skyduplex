#!/usr/bin/env python3
"""Pre-push / CI open-source hygiene gate for SkyDuplex.

Verifies that no private cluster filesystem paths, local config/secret files,
hardcoded API keys/tokens, or user-supplied denylist patterns exist in a release tree.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
from typing import List, Optional, Tuple

FORBIDDEN_FILENAMES = {
    ".env.local",
    ".dev.vars",
    "paths.yaml",
    "slurm_env.sh",
}

FORBIDDEN_PATH_PREFIXES = (
    "web/",
    "logs/",
    "docs/audits/",
)

GENERIC_DENYLIST_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cluster_home_path", re.compile(r"/cluster-home/")),
    ("private_oss_mount", re.compile(r"(?:^|[\s\"'=(])/oss/")),
    ("private_oss_vendor", re.compile(r"\bstellaredge\b", re.IGNORECASE)),
    ("private_oss_bucket", re.compile(r"env-reconstruct", re.IGNORECASE)),
    ("private_oss_endpoint", re.compile(r"oss-cn-shenzhen", re.IGNORECASE)),
    ("private_cluster_node", re.compile(r"\b(?:szgpu0[1-4]|login0[1-4]|slurmctld)\b", re.IGNORECASE)),
    ("private_conda_path", re.compile(r"(?:/cluster-home/|/home/[A-Za-z0-9._-]+/)miniforge3")),
    ("internal_teacher_domain", re.compile(r"api\.muzeai\.top", re.IGNORECASE)),
    ("internal_teacher_alias", re.compile(r"gpt-6\.2-sol", re.IGNORECASE)),
    ("private_portal_domain", re.compile(r"traly\.org", re.IGNORECASE)),
    ("hardcoded_local_proxy", re.compile(r"127\.0\.0\.1:1056")),
    ("aliyun_access_key", re.compile(r"\bLTAI[A-Za-z0-9]{12,}\b")),
    ("github_secret_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("openai_secret_key", re.compile(r"\bsk-[A-Za-z0-9]{24,}\b")),
    ("hf_secret_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("private_key_header", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".json", ".sh", ".cfg", ".ini", ".jinja", ".gitignore",
}


def _iter_repo_files(root: Path) -> List[Path]:
    git_dir = root / ".git"
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            rels = [p for p in proc.stdout.decode("utf-8", errors="replace").split("\0") if p]
            return [root / r for r in rels if (root / r).is_file()]
    return [
        p
        for p in root.rglob("*")
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
    ]


def _load_extra_patterns(extra_file: Optional[Path]) -> List[Tuple[str, re.Pattern[str]]]:
    if extra_file is None or not extra_file.is_file():
        return []
    out: List[Tuple[str, re.Pattern[str]]] = []
    for idx, raw in enumerate(extra_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.append((f"extra_{idx}", re.compile(line)))
    return out


def check_hygiene(root: Path, *, extra_patterns_file: Optional[Path] = None) -> List[str]:
    violations: List[str] = []
    self_rel = "scripts/check_oss_hygiene.py"
    patterns = list(GENERIC_DENYLIST_PATTERNS) + _load_extra_patterns(extra_patterns_file)

    for path in _iter_repo_files(root):
        rel = path.relative_to(root).as_posix()
        if rel == self_rel:
            continue
        if path.name in FORBIDDEN_FILENAMES:
            violations.append(f"FORBIDDEN_FILE: {rel}")
            continue
        if any(rel.startswith(prefix) for prefix in FORBIDDEN_PATH_PREFIXES):
            violations.append(f"FORBIDDEN_PATH: {rel}")
            continue

        if path.suffix.lower() not in TEXT_EXTENSIONS and path.name not in (".gitignore", ".env.example", "LICENSE"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in patterns:
                if pat.search(line):
                    violations.append(f"{label}: {rel}:{lineno}: {line.strip()[:120]}")

    return violations


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check repository for private/internal leaks before OSS push.")
    parser.add_argument("repo_root", nargs="?", default=".", help="Repository root directory (default: .)")
    parser.add_argument(
        "--extra-patterns-file",
        type=Path,
        default=None,
        help="Optional newline-delimited regex file for org/private-repo specific checks.",
    )
    args = parser.parse_args(argv)

    root = Path(args.repo_root).resolve()
    violations = check_hygiene(root, extra_patterns_file=args.extra_patterns_file)
    if violations:
        print(f"HYGIENE CHECK FAILED ({len(violations)} issues) in {root}:", file=sys.stderr)
        for v in violations[:50]:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(f"HYGIENE CHECK PASSED: 0 issues in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
