"""Unit tests for the generic public-release safety scanner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_safety_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "check_public_safety.py"
    spec = importlib.util.spec_from_file_location("check_public_safety", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_safety_self_pass_on_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SAFETY_EXTRA_PATTERNS", raising=False)
    mod = _load_safety_module()
    violations = mod.scan_repository(mod.REPO_ROOT)
    assert violations == []


def test_public_safety_env_extra_patterns_json_and_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_safety_module()
    (tmp_path / "notes.md").write_text("contains secret_project_codename_42 here\n", encoding="utf-8")

    # Clean without extra patterns
    monkeypatch.delenv("SAFETY_EXTRA_PATTERNS", raising=False)
    assert mod.scan_repository(tmp_path) == []

    # JSON array via SAFETY_EXTRA_PATTERNS
    monkeypatch.setenv("SAFETY_EXTRA_PATTERNS", json.dumps([r"secret_project_codename_\d+"]))
    v_json = mod.scan_repository(tmp_path)
    assert len(v_json) == 1
    assert "notes.md:1" in v_json[0]

    # Newline-separated via SAFETY_EXTRA_PATTERNS
    monkeypatch.setenv("SAFETY_EXTRA_PATTERNS", "# comment\nsecret_project_codename_42\n")
    v_lines = mod.scan_repository(tmp_path)
    assert len(v_lines) == 1
    assert "notes.md:1" in v_lines[0]


def test_public_safety_local_extra_file_and_generic_detectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SAFETY_EXTRA_PATTERNS", raising=False)
    mod = _load_safety_module()

    # Local gitignored pattern file should catch matches without triggering on itself
    (tmp_path / mod.LOCAL_EXTRA_PATTERNS_FILE).write_text(
        json.dumps({"internal_tag": "custom_private_token_999"}), encoding="utf-8"
    )
    (tmp_path / "clean.txt").write_text("contact dev@example.com or user@users.noreply.github.com\n", encoding="utf-8")
    assert mod.scan_repository(tmp_path) == []

    # Trigger local pattern + generic patterns (constructed dynamically so this test file stays clean)
    sample_home = "/".join(["", "Users", "alice", "workspace"]) + "/"
    sample_bucket = "://".join(["gs", "private-bucket-123"])
    sample_key = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    sample_email = "real.person" + "@" + "corp-domain.io"
    (tmp_path / "bad.py").write_text(
        "\n".join(
            [
                "custom_private_token_999",
                sample_home,
                sample_bucket,
                sample_key,
                sample_email,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "weights.onnx").write_bytes(b"dummy")

    violations = mod.scan_repository(tmp_path)
    rules = " | ".join(violations)
    assert "internal_tag" in rules
    assert "abs_user_home_path" in rules
    assert "cloud_bucket_uri" in rules
    assert "api_key_or_token" in rules
    assert "email_address" in rules
    assert "FORBIDDEN_EXT" in rules
