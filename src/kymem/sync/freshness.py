"""Read-only local freshness and current-state diagnostics (migrated from current_state.py)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from kymem.config import KyMemConfig

_RECORD_HEAD_BYTES = 4096
_RECORDED_AT_RE = re.compile(r'"recorded_at"\s*:\s*"([^"]+)"|^\s*recorded_at\s*:\s*(.+)$', re.MULTILINE)
_TITLE_RE = re.compile(r'"title"\s*:\s*"([^"]+)"|^\s*title\s*:\s*(.+)$|^#\s+(.+)$', re.MULTILINE)


@dataclass(frozen=True, slots=True)
class FreshnessReport:
    """Result of ``check_freshness``."""

    as_of: str
    root: str | None
    ok: bool
    problems: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["problems"] = list(self.problems)
        return data


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.now(timezone.utc) if ts is None else datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _inspect_registry(root: Path, pointer_rel: str) -> dict[str, Any]:
    pointer = root / pointer_rel
    if not pointer.exists() and not pointer.is_symlink():
        return {"exists": False, "path": str(pointer), "name": None, "target": None, "target_exists": False}
    try:
        resolved = pointer.resolve(strict=False)
        name = resolved.name
        target_exists = resolved.is_dir()
    except OSError:
        resolved = pointer
        name = None
        target_exists = False
    return {
        "exists": True,
        "path": str(pointer),
        "name": name,
        "target": str(resolved),
        "target_exists": target_exists,
    }


def _inspect_records(root: Path, records_rel: str, limit: int) -> list[dict[str, str]]:
    records_dir = root / records_rel
    if not records_dir.is_dir():
        return []
    entries: list[tuple[str, dict[str, str]]] = []
    for path in records_dir.glob("*.md"):
        if not path.is_file():
            continue
        try:
            head = path.read_bytes()[:_RECORD_HEAD_BYTES].decode("utf-8", errors="replace")
        except OSError:
            continue
        rec_match = _RECORDED_AT_RE.search(head)
        recorded_at = (
            (rec_match.group(1) or rec_match.group(2) or "").strip().strip("\"'")
            if rec_match
            else ""
        )
        title_match = _TITLE_RE.search(head)
        title = (
            (title_match.group(1) or title_match.group(2) or title_match.group(3) or "").strip().strip("\"'")
            if title_match
            else path.stem
        )
        sort_key = recorded_at or _utc_iso(path.stat().st_mtime)
        entries.append(
            (
                sort_key,
                {
                    "file": path.relative_to(root).as_posix(),
                    "recorded_at": recorded_at,
                    "title": title,
                },
            )
        )
    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries[: max(0, limit)]]


def _inspect_handoff(root: Path, handoff_glob: str) -> dict[str, Any] | None:
    matches = [p for p in root.glob(handoff_glob) if p.is_file()]
    if not matches:
        return None
    newest = max(matches, key=lambda p: p.stat().st_mtime)
    try:
        st = newest.stat()
        lines = newest.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    heading = next((line.strip() for line in lines if line.strip().startswith("#")), "")
    summary = next(
        (line.strip()[:300] for line in lines if line.strip() and not line.strip().startswith("#")),
        "",
    )
    return {
        "file": newest.relative_to(root).as_posix(),
        "mtime_utc": _utc_iso(st.st_mtime),
        "heading": heading,
        "summary": summary,
    }


def _inspect_sync_state(config: KyMemConfig) -> dict[str, Any]:
    index_path = config.recall_index
    vectors_info: dict[str, Any] = {"path": str(index_path), "exists": False, "bytes": 0, "mtime_utc": None}
    if index_path.is_file():
        try:
            st = index_path.stat()
            vectors_info = {
                "path": str(index_path),
                "exists": True,
                "bytes": st.st_size,
                "mtime_utc": _utc_iso(st.st_mtime),
            }
        except OSError:
            pass

    systemd_info: dict[str, Any] | None = None
    unit = config.sync.systemd_unit
    if unit:
        try:
            proc = subprocess.run(
                [
                    "systemctl",
                    "--user",
                    "show",
                    unit,
                    "--timestamp=unix",
                    "-p",
                    "Result",
                    "-p",
                    "ExecMainExitTimestamp",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                parsed: dict[str, str] = {}
                for line in proc.stdout.splitlines():
                    if "=" in line:
                        k, _, v = line.partition("=")
                        parsed[k.strip()] = v.strip()
                systemd_info = {
                    "unit": unit,
                    "result": parsed.get("Result", ""),
                    "exec_main_exit_timestamp": parsed.get("ExecMainExitTimestamp", ""),
                }
        except (OSError, subprocess.TimeoutExpired):
            systemd_info = {"unit": unit, "result": "unavailable"}

    peer_last_path = config.sync.audit_dir / "peer-last-sync.json"
    peer_last: dict[str, Any] | None = None
    if peer_last_path.is_file():
        try:
            raw = json.loads(peer_last_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                peer_last = {
                    "path": str(peer_last_path),
                    "utc": raw.get("utc"),
                    "remote": raw.get("remote"),
                    "commit": raw.get("commit"),
                    "actions": len(raw.get("actions", [])) if isinstance(raw.get("actions"), list) else 0,
                    "conflicts": len(raw.get("conflicts", [])) if isinstance(raw.get("conflicts"), list) else 0,
                }
        except (OSError, json.JSONDecodeError):
            peer_last = {"path": str(peer_last_path), "utc": None, "error": "unreadable"}

    return {
        "vectors": vectors_info,
        "systemd": systemd_info,
        "peer_last_sync": peer_last,
    }


def collect_current_state(
    config: KyMemConfig,
    *,
    root: Path | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Collect a full read-only snapshot of project pointers, recall index, and sync freshness."""
    resolved_root = root if root is not None else config.sync.project_root
    registry_data = (
        _inspect_registry(resolved_root, config.sync.registry_pointer)
        if resolved_root is not None
        else None
    )
    records_data = (
        _inspect_records(resolved_root, config.sync.records_dir, limit)
        if resolved_root is not None
        else []
    )
    handoff_data = (
        _inspect_handoff(resolved_root, config.sync.handoff_glob)
        if resolved_root is not None
        else None
    )
    return {
        "as_of": _utc_iso(),
        "root": str(resolved_root) if resolved_root is not None else None,
        "registry": registry_data,
        "records": records_data,
        "handoff": handoff_data,
        "sync": _inspect_sync_state(config),
    }


def check_freshness(
    config: KyMemConfig,
    *,
    root: Path | None = None,
    now: datetime | None = None,
) -> FreshnessReport:
    """Evaluate local freshness invariants and return pass/fail problems list."""
    snapshot = collect_current_state(config, root=root, limit=1)
    problems: list[str] = []
    ref_now = now or datetime.now(timezone.utc)

    resolved_root = root if root is not None else config.sync.project_root
    if resolved_root is not None:
        reg = snapshot.get("registry") or {}
        if not reg.get("exists") or not reg.get("target_exists"):
            problems.append(
                f"registry pointer missing or invalid: {resolved_root / config.sync.registry_pointer}"
            )

    sync_info = snapshot["sync"]
    vectors = sync_info["vectors"]
    if not vectors.get("exists"):
        problems.append(f"recall vectors index missing: {vectors.get('path')}")

    peer_last = sync_info.get("peer_last_sync")
    if peer_last is None:
        problems.append(f"peer-last-sync.json missing under {config.sync.audit_dir}")
    else:
        raw_utc = peer_last.get("utc")
        parsed_dt = _parse_iso_utc(raw_utc) if isinstance(raw_utc, str) else None
        if parsed_dt is None:
            problems.append("peer-last-sync.json has missing or invalid utc timestamp")
        else:
            age_s = (ref_now - parsed_dt).total_seconds()
            if age_s > config.sync.audit_max_age_seconds:
                problems.append(
                    f"peer-last-sync.json is stale ({int(age_s)}s > {config.sync.audit_max_age_seconds}s)"
                )

    return FreshnessReport(
        as_of=snapshot["as_of"],
        root=snapshot["root"],
        ok=(len(problems) == 0),
        problems=tuple(problems),
    )


def format_current_state_markdown(snapshot: dict[str, Any]) -> str:
    """Render ``collect_current_state`` output as concise human-readable Markdown."""
    lines = [
        "# Current pointers (generated; do not edit)",
        "",
        f"- As of: `{snapshot['as_of']}`",
    ]
    if snapshot.get("root"):
        lines.append(f"- Project root: `{snapshot['root']}`")
    reg = snapshot.get("registry")
    if isinstance(reg, dict):
        lines.append(
            f"- Registry current: `{reg.get('name')}` (`{'ok' if reg.get('target_exists') else 'missing'}`)"
        )
    handoff = snapshot.get("handoff")
    if isinstance(handoff, dict):
        lines.append(f"- Latest handoff: `{handoff['file']}` ({handoff['mtime_utc']})")
        if handoff.get("summary"):
            lines.append(f"  - {handoff['summary']}")
    records = snapshot.get("records") or []
    if records:
        lines.append("")
        lines.append("## Recent records")
        for rec in records:
            lines.append(f"- `{rec['file']}` ({rec.get('recorded_at') or 'unknown'}) — {rec['title']}")
    sync_info = snapshot.get("sync") or {}
    vectors = sync_info.get("vectors") or {}
    lines.append("")
    lines.append("## Sync & recall")
    lines.append(
        f"- Vectors: `{vectors.get('path')}` "
        f"({'exists, ' + str(vectors.get('bytes', 0)) + ' bytes' if vectors.get('exists') else 'missing'})"
    )
    peer = sync_info.get("peer_last_sync")
    if isinstance(peer, dict):
        lines.append(
            f"- Last peer sync: `{peer.get('utc')}` (actions={peer.get('actions')}, conflicts={peer.get('conflicts')})"
        )
    else:
        lines.append("- Last peer sync: missing")
    return "\n".join(lines) + "\n"
