#!/usr/bin/env python3
"""Static public-release safety scanner for keiba-causal-ml.

Verifies that the repository contains:
  1. Zero forbidden binary / dataset / model weight files.
  2. Zero generic secret tokens, PEM private key headers, non-example email addresses,
     OS absolute user home paths, or cloud storage bucket URIs.
  3. Zero matches against optional private extra regex patterns supplied at runtime via:
       - environment variable `SAFETY_EXTRA_PATTERNS` (JSON array/object or newline-separated), or
       - gitignored local file `.safety_extra_patterns.json` at the repository root.

Exits 0 on clean pass, non-zero if any violation is detected.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_EXTRA_PATTERNS_FILE = ".safety_extra_patterns.json"

FORBIDDEN_EXTENSIONS = {
    ".parquet",
    ".duckdb",
    ".db",
    ".sqlite",
    ".jsonl",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".pkl",
    ".joblib",
    ".onnx",
    ".bin",
    ".h5",
    ".npz",
}

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".json",
    ".yaml",
    ".yml",
    ".svg",
    ".sh",
    ".cfg",
    ".ini",
    ".gitignore",
}

ALLOWED_EMAIL_DOMAINS = (
    "noreply.github.com",
    "example.com",
    "example.org",
    "example.net",
    "localhost",
)

GENERIC_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "api_key_or_token",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|AIza[0-9A-Za-z\-_]{30,}|AKIA[0-9A-Z]{16})\b"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b"),
    ),
    (
        "private_key_header",
        re.compile(r"-{5}BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-{5}"),
    ),
    (
        "email_address",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    (
        "abs_user_home_path",
        re.compile(
            r"(?:(?<![A-Za-z0-9_])/(?:Users|home|root)/[A-Za-z0-9._-]+/"
            r"|(?<![A-Za-z0-9_])[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\)"
        ),
    ),
    (
        "cloud_bucket_uri",
        re.compile(r"\b(?:gs|s3)://[a-z0-9][a-z0-9._-]{1,}\b", re.IGNORECASE),
    ),
]

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_FILES = {LOCAL_EXTRA_PATTERNS_FILE}


def _parse_extra_spec(raw: object, source_prefix: str) -> List[Tuple[str, re.Pattern[str]]]:
    compiled: List[Tuple[str, re.Pattern[str]]] = []
    if isinstance(raw, dict):
        for name, pat in raw.items():
            if isinstance(pat, str) and pat.strip():
                compiled.append((f"{source_prefix}:{name}", re.compile(pat, re.IGNORECASE)))
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, str) and item.strip():
                compiled.append((f"{source_prefix}_{idx}", re.compile(item, re.IGNORECASE)))
            elif isinstance(item, dict) and isinstance(item.get("pattern"), str) and item["pattern"].strip():
                name = str(item.get("name") or f"{source_prefix}_{idx}")
                compiled.append((name, re.compile(item["pattern"], re.IGNORECASE)))
    return compiled


def load_extra_patterns(
    root: Path,
    env_var: str = "SAFETY_EXTRA_PATTERNS",
) -> List[Tuple[str, re.Pattern[str]]]:
    """Load optional private regex patterns from env var and gitignored local JSON file."""
    patterns: List[Tuple[str, re.Pattern[str]]] = []

    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        if env_val.startswith("[") or env_val.startswith("{"):
            parsed = json.loads(env_val)
            patterns.extend(_parse_extra_spec(parsed, "extra_env"))
        else:
            lines = [ln.strip() for ln in env_val.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            patterns.extend(_parse_extra_spec(lines, "extra_env"))

    local_file = root / LOCAL_EXTRA_PATTERNS_FILE
    if local_file.is_file():
        parsed = json.loads(local_file.read_text(encoding="utf-8"))
        patterns.extend(_parse_extra_spec(parsed, "extra_file"))

    return patterns


def _is_allowed_email(match_text: str) -> bool:
    if "@" not in match_text:
        return False
    domain = match_text.rsplit("@", 1)[1].lower()
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS)


def scan_repository(
    root: Path,
    extra_patterns: Optional[Sequence[Tuple[str, re.Pattern[str]]]] = None,
) -> List[str]:
    violations: List[str] = []
    active_patterns: List[Tuple[str, re.Pattern[str]]] = list(GENERIC_PATTERNS)
    if extra_patterns is None:
        active_patterns.extend(load_extra_patterns(root))
    else:
        active_patterns.extend(extra_patterns)

    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name in SKIP_FILES:
            continue

        rel = path.relative_to(root).as_posix()
        suffix = path.suffix.lower()

        if suffix in FORBIDDEN_EXTENSIONS:
            violations.append(f"[FORBIDDEN_EXT] {rel} (extension {suffix} is disallowed in public release)")
            continue

        if suffix in TEXT_EXTENSIONS or path.name in {"LICENSE", ".gitignore"}:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                violations.append(f"[READ_ERROR] {rel}: {exc}")
                continue

            for lineno, line in enumerate(text.splitlines(), start=1):
                for rule_name, pattern in active_patterns:
                    m = pattern.search(line)
                    if not m:
                        continue
                    if rule_name == "email_address" and _is_allowed_email(m.group(0)):
                        continue
                    violations.append(f"[{rule_name}] {rel}:{lineno}: matched {m.group(0)!r}")

    return violations


def main() -> int:
    violations = scan_repository(REPO_ROOT)
    if violations:
        print(f"PUBLIC SAFETY CHECK FAILED ({len(violations)} issue(s)):")
        for v in violations:
            print(f"  - {v}")
        return 1
    n_files = sum(
        1
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and p.name not in SKIP_FILES and not any(part in SKIP_DIRS for part in p.parts)
    )
    print(f"PUBLIC SAFETY CHECK PASSED: {n_files} files scanned, 0 violations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
