"""Local-first hybrid recall engine (BGE UDS daemon + lexical fallback + lifecycle hooks)."""

from __future__ import annotations

from pathlib import Path

from kymem.recall.hook import (
    RecallEngine,
    SearchHit,
    SearchResponse,
    detect_client,
    detect_project,
    run_hook_stdin,
)


def bundled_daemon_path() -> Path:
    """Return the absolute path to the bundled Node.js BGE recall daemon script."""
    return Path(__file__).resolve().parent / "daemon.mjs"


__all__ = [
    "RecallEngine",
    "SearchHit",
    "SearchResponse",
    "bundled_daemon_path",
    "detect_client",
    "detect_project",
    "run_hook_stdin",
]
