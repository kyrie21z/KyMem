"""Session state persistence, transcript compaction detection, and structured recall logs."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_STATE_FILES = 200
MAX_INJECTED_KEYS = 100
_COMPACTION_TYPES = frozenset({"CHECKPOINT", "compacted", "context_compacted"})
_RESERVED_STATE_FILES = frozenset({"hybrid_corpus_cache.json", "lifecycle_stats.json"})


def safe_conversation_id(conv_id: str) -> str:
    """Sanitize a conversation/session identifier for use as a filename."""
    cleaned = _SAFE_ID_RE.sub("_", (conv_id or "default").strip()).strip("._")
    return (cleaned or "default")[:96]


def default_session_state() -> dict[str, Any]:
    """Return a fresh session state dictionary."""
    return {
        "last_input_hash": "",
        "injected_keys": {},
        "refreshed_keys": [],
        "recall_turn": 0,
        "turn_count": 0,
        "last_num_steps": 0,
        "last_recited_invocation": 0,
        "last_transcript_offset": 0,
        "last_checkpoint_count": 0,
        "profile_hash": "",
    }


def load_session_state(state_dir: Path, conv_id: str) -> dict[str, Any]:
    """Load persisted session state, migrating legacy list-typed injected_keys to dict."""
    base = default_session_state()
    path = state_dir / f"{safe_conversation_id(conv_id)}.json"
    if not path.is_file():
        return base
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base
    if not isinstance(raw, dict):
        return base

    base.update(raw)
    injected = base.get("injected_keys")
    if isinstance(injected, list):
        base["injected_keys"] = {str(k): 0 for k in injected if isinstance(k, str)}
    elif isinstance(injected, dict):
        base["injected_keys"] = {
            str(k): int(v) if isinstance(v, (int, float)) else 0
            for k, v in injected.items()
        }
    else:
        base["injected_keys"] = {}

    refreshed = base.get("refreshed_keys")
    if not isinstance(refreshed, list):
        base["refreshed_keys"] = []
    else:
        base["refreshed_keys"] = [str(k) for k in refreshed if isinstance(k, str)]
    return base


def prune_injected_keys(injected: dict[str, int], *, limit: int = MAX_INJECTED_KEYS) -> dict[str, int]:
    """Retain at most ``limit`` most-recently-recalled keys deterministically."""
    if len(injected) <= limit:
        return injected
    ordered = sorted(injected.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    return dict(ordered[:limit])


def save_session_state(
    state_dir: Path,
    conv_id: str,
    state: dict[str, Any],
    *,
    reserved_files: Collection[str] = (),
) -> None:
    """Atomically persist session state and prune oldest state files beyond MAX_STATE_FILES."""
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    state["injected_keys"] = prune_injected_keys(state.get("injected_keys", {}))
    target = state_dir / f"{safe_conversation_id(conv_id)}.json"
    tmp_path = state_dir / f".{target.name}.{os.getpid()}.tmp"
    try:
        tmp_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return

    protected = _RESERVED_STATE_FILES | frozenset(reserved_files)
    try:
        json_files = [
            p
            for p in state_dir.glob("*.json")
            if p.is_file() and p.name not in protected
        ]
        if len(json_files) > MAX_STATE_FILES:
            json_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for stale in json_files[MAX_STATE_FILES:]:
                stale.unlink(missing_ok=True)
    except OSError:
        pass


def resolve_transcript_path(
    payload: Mapping[str, Any],
    conv_id: str,
    transcript_roots: Sequence[Path],
) -> Path | None:
    """Resolve transcript JSONL path from hook payload or fallback brain directories."""
    raw = payload.get("transcriptPath") or payload.get("transcript_path")
    if isinstance(raw, str) and raw.strip():
        candidate = Path(raw.strip()).expanduser()
        return candidate

    safe_id = safe_conversation_id(conv_id)
    if not conv_id or safe_id == "default":
        return None
    for root in transcript_roots:
        candidate = root / safe_id / ".system_generated" / "logs" / "transcript.jsonl"
        if candidate.is_file():
            return candidate
    return None


def scan_transcript_checkpoints(path: Path | None, last_offset: int) -> tuple[int, int]:
    """Incrementally scan a transcript JSONL file for compaction markers.

    Returns ``(new_offset, new_checkpoint_events)``. Incomplete trailing lines without
    a trailing newline are left unread for the next invocation; file truncation resets
    the offset to 0.
    """
    if path is None or not path.is_file():
        return max(0, last_offset), 0

    try:
        size = path.stat().st_size
    except OSError:
        return max(0, last_offset), 0

    offset = 0 if size < last_offset else max(0, last_offset)
    checkpoints = 0
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
    except OSError:
        return offset, 0

    if not chunk:
        return offset, 0

    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        return offset, 0

    complete = chunk[: last_nl + 1]
    new_offset = offset + len(complete)

    for raw_line in complete.splitlines():
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        ev_type = obj.get("type")
        if ev_type in _COMPACTION_TYPES:
            checkpoints += 1
        elif ev_type == "event_msg":
            inner = obj.get("payload")
            if isinstance(inner, dict) and inner.get("type") in _COMPACTION_TYPES:
                checkpoints += 1

    return new_offset, checkpoints


def log_hook_event(log_path: Path, event: str, **fields: Any) -> None:
    """Append a structured single-line diagnostic event to the recall log."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        parts = [ts, event]
        for key, value in fields.items():
            parts.append(f"{key}={value}")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(" ".join(parts) + "\n")
    except OSError:
        pass
