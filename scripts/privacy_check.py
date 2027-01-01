#!/usr/bin/env python3
"""Zero-dependency repository privacy scanner for KyMem."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys

_SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
    }
)
_ALLOWED_EMAIL_DOMAINS = frozenset({"example.com", "example.org"})

_UNIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+/")
_WIN_HOME_RE = re.compile(r"C:" r"\\Users\\" r"[A-Za-z0-9._-]+\\")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
_PRIVATE_IP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"(?<![0-9.])10\.{_OCTET}\.{_OCTET}\.{_OCTET}(?![0-9.])"),
    re.compile(rf"(?<![0-9.])192\.168\.{_OCTET}\.{_OCTET}(?![0-9.])"),
    re.compile(rf"(?<![0-9.])172\.(?:1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET}(?![0-9.])"),
    re.compile(rf"(?<![0-9.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.{_OCTET}\.{_OCTET}(?![0-9.])"),
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgho_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN " r"(?:RSA |EC |OPENSSH )?" r"PRIVATE KEY-----"),
)


@dataclass(frozen=True, slots=True)
class Finding:
    """Single privacy scan violation."""

    path: str
    line: int
    rule: str

    def format(self) -> str:
        return f"{self.path}:{self.line}:{self.rule}"


def _parse_extra_terms(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = env.get("KYMEM_PRIVACY_EXTRA_TERMS", "")
    terms = [item.strip().lower() for item in raw.split(",") if item.strip()]
    return tuple(dict.fromkeys(terms))


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _should_skip_dir(dirname: str) -> bool:
    return dirname in _SKIP_DIRS or dirname.endswith(".egg-info")


def scan_text(
    text: str,
    rel_path: str,
    *,
    extra_terms: Sequence[str] = (),
) -> list[Finding]:
    """Scan UTF-8 text line by line and return privacy findings."""
    findings: list[Finding] = []
    lowered_terms = tuple(term.lower() for term in extra_terms if term)

    for line_no, line in enumerate(text.splitlines(), start=1):
        if _UNIX_HOME_RE.search(line) or _WIN_HOME_RE.search(line):
            findings.append(Finding(path=rel_path, line=line_no, rule="abs_home_path"))

        for match in _EMAIL_RE.finditer(line):
            domain = match.group(1).lower()
            if domain not in _ALLOWED_EMAIL_DOMAINS:
                findings.append(Finding(path=rel_path, line=line_no, rule="email"))
                break

        if any(pattern.search(line) for pattern in _PRIVATE_IP_PATTERNS):
            findings.append(Finding(path=rel_path, line=line_no, rule="private_ip"))

        if any(pattern.search(line) for pattern in _SECRET_PATTERNS):
            findings.append(Finding(path=rel_path, line=line_no, rule="secret_token"))

        if lowered_terms:
            lowered_line = line.lower()
            if any(term in lowered_line for term in lowered_terms):
                findings.append(Finding(path=rel_path, line=line_no, rule="extra_term"))

    return findings


def scan_directory(
    root: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> list[Finding]:
    """Recursively scan text files under ``root`` for privacy leaks."""
    env_map = os.environ if env is None else env
    extra_terms = _parse_extra_terms(env_map)
    findings: list[Finding] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not _should_skip_dir(name))
        base = Path(dirpath)
        for filename in sorted(filenames):
            if filename == ".git":
                continue
            file_path = base / filename
            if file_path.is_symlink():
                continue
            try:
                raw = file_path.read_bytes()
            except OSError:
                continue
            if _is_binary_bytes(raw[:8192]):
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            rel_path = file_path.relative_to(root).as_posix()
            findings.extend(scan_text(text, rel_path, extra_terms=extra_terms))

    return findings


def main(argv: Sequence[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        prog="privacy_check.py",
        description="Scan repository text files for personal paths, emails, private IPs, and secrets.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Root directory to scan (defaults to repository root).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"privacy_check: root is not a directory: {root}", file=sys.stderr)
        return 2

    findings = scan_directory(root)
    for finding in findings:
        print(finding.format())
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
