"""Local-first lifecycle telemetry, frontmatter status authority, and staleness decay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator, Literal

if TYPE_CHECKING:
    from kymem.config import KyMemConfig
    from kymem.recall.corpus import CorpusDocument

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

LifecycleStatus = Literal["active", "stale", "archived"]

DEFAULT_STALE_AFTER_DAYS = 45
DEFAULT_STALE_DECAY = 0.65
DEFAULT_LIFECYCLE_FILENAME = "lifecycle_stats.json"
_LIFECYCLE_STORE_VERSION = 1

_VALID_STATUSES: frozenset[str] = frozenset({"active", "stale", "archived"})
_STATUS_ALIASES: Mapping[str, LifecycleStatus] = {
    "active": "active",
    "stale": "stale",
    "archived": "archived",
    "retired": "archived",
}


@dataclass(frozen=True, slots=True)
class FrontmatterLifecycle:
    """Authoritative lifecycle hints parsed from Markdown YAML frontmatter."""

    status: LifecycleStatus | None = None
    superseded_by: str = ""
    deprecated_reason: str = ""
    updated_at: str = ""


@dataclass(frozen=True, slots=True)
class LifecycleRecord:
    """Persisted local telemetry for one knowledge entry."""

    key: str
    entry_id: str
    kind: str
    hits: int = 0
    first_seen_at: str = ""
    last_hit_at: str = ""
    consecutive_unused_days: int = 0
    status: LifecycleStatus = "active"
    deprecated_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "kind": self.kind,
            "hits": self.hits,
            "first_seen_at": self.first_seen_at,
            "last_hit_at": self.last_hit_at,
            "consecutive_unused_days": self.consecutive_unused_days,
            "status": self.status,
            "deprecated_reason": self.deprecated_reason,
        }


@dataclass(frozen=True, slots=True)
class EntryLifecycleView:
    """Resolved lifecycle state combining Markdown authority and local telemetry."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    section: str
    status: LifecycleStatus
    status_source: str
    hits: int
    first_seen_at: str
    last_hit_at: str
    consecutive_unused_days: int
    superseded_by: str = ""
    deprecated_reason: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "kind": self.kind,
            "key": self.key,
            "title": self.title,
            "target": str(self.target),
            "section": self.section,
            "status": self.status,
            "status_source": self.status_source,
            "hits": self.hits,
            "first_seen_at": self.first_seen_at,
            "last_hit_at": self.last_hit_at,
            "consecutive_unused_days": self.consecutive_unused_days,
            "superseded_by": self.superseded_by,
            "deprecated_reason": self.deprecated_reason,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class LifecycleStatsReport:
    """Summary of knowledge base hit telemetry and lifecycle health."""

    generated_at: str
    stats_path: str
    stale_days_threshold: int
    total: int
    counts: dict[str, int]
    hottest: tuple[EntryLifecycleView, ...]
    stale_entries: tuple[EntryLifecycleView, ...]
    never_hit_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "stats_path": self.stats_path,
            "stale_days_threshold": self.stale_days_threshold,
            "total": self.total,
            "counts": dict(self.counts),
            "never_hit_count": self.never_hit_count,
            "hottest": [item.to_dict() for item in self.hottest],
            "stale_entries": [item.to_dict() for item in self.stale_entries],
        }


@dataclass(frozen=True, slots=True)
class ArchiveCandidatesReport:
    """Read-only list of entries recommended for archival review."""

    generated_at: str
    stats_path: str
    stale_days_threshold: int
    candidates: tuple[EntryLifecycleView, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "stats_path": self.stats_path,
            "stale_days_threshold": self.stale_days_threshold,
            "count": len(self.candidates),
            "candidates": [item.to_dict() for item in self.candidates],
        }


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _format_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_timestamp(raw: str) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        if len(text) >= 10:
            try:
                dt = datetime.fromisoformat(text[:10])
            except ValueError:
                return None
        else:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _days_between(anchor: datetime | None, now: datetime) -> int:
    if anchor is None:
        return 0
    delta = now - anchor
    return max(0, int(delta.total_seconds() // 86400))


def _unquote_yaml_scalar(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    if cleaned[0] in ("'", '"'):
        quote = cleaned[0]
        end = cleaned.find(quote, 1)
        if end != -1:
            return cleaned[1:end].strip()
    if " #" in cleaned:
        cleaned = cleaned.split(" #", 1)[0].strip()
    return cleaned


def parse_frontmatter_lifecycle(raw_frontmatter: str) -> FrontmatterLifecycle:
    """Parse lightweight YAML frontmatter lifecycle fields without external dependencies."""
    if not raw_frontmatter or not raw_frontmatter.strip():
        return FrontmatterLifecycle()

    status: LifecycleStatus | None = None
    superseded_by = ""
    deprecated_reason = ""
    updated_at = ""
    created_at = ""

    for raw_line in raw_frontmatter.splitlines():
        if not raw_line or raw_line[0].isspace():
            continue
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, raw_val = stripped.split(":", 1)
        norm_key = key.strip().lower().replace("-", "_")
        val = _unquote_yaml_scalar(raw_val)
        if not val or val.lower() in {"null", "none", "~"}:
            continue

        if norm_key == "status":
            mapped = _STATUS_ALIASES.get(val.lower())
            if mapped is not None:
                status = mapped
        elif norm_key == "superseded_by":
            superseded_by = val
        elif norm_key in ("deprecated_reason", "deprecation_reason"):
            deprecated_reason = val
        elif norm_key in ("updated_at", "updated", "last_updated", "last_verified"):
            if not updated_at:
                updated_at = val
        elif norm_key in ("created_at", "created", "date"):
            if not created_at:
                created_at = val

    return FrontmatterLifecycle(
        status=status,
        superseded_by=superseded_by,
        deprecated_reason=deprecated_reason,
        updated_at=updated_at or created_at,
    )


@contextmanager
def _acquire_file_lock(lock_path: Path, *, timeout_s: float = 0.05) -> Iterator[bool]:
    """Acquire an advisory inter-process lock with a short non-blocking timeout."""
    if fcntl is None:  # pragma: no cover - non-POSIX fallback
        yield True
        return
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        yield False
        return

    acquired = False
    deadline = time.monotonic() + max(0.0, timeout_s)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.002)
            except OSError:
                break
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _parse_record(key: str, raw: Mapping[str, Any]) -> LifecycleRecord | None:
    entry_id = str(raw.get("entry_id") or "").strip()
    if not entry_id:
        entry_id = key.split(":", 1)[1] if ":" in key else key
    kind = str(raw.get("kind") or "").strip()
    if not kind:
        kind = "lesson" if key.startswith("lesson:") else "ref"
    try:
        hits = max(0, int(raw.get("hits", 0)))
    except (TypeError, ValueError):
        hits = 0
    try:
        unused = max(0, int(raw.get("consecutive_unused_days", 0)))
    except (TypeError, ValueError):
        unused = 0
    raw_status = str(raw.get("status") or "active").strip().lower()
    status: LifecycleStatus = _STATUS_ALIASES.get(raw_status, "active")
    return LifecycleRecord(
        key=key,
        entry_id=entry_id,
        kind=kind,
        hits=hits,
        first_seen_at=str(raw.get("first_seen_at") or ""),
        last_hit_at=str(raw.get("last_hit_at") or ""),
        consecutive_unused_days=unused,
        status=status,
        deprecated_reason=str(raw.get("deprecated_reason") or ""),
    )


def load_lifecycle_store(path: Path) -> dict[str, LifecycleRecord]:
    """Load persisted lifecycle telemetry JSON; returns an empty dict on missing/corrupt files."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    records: dict[str, LifecycleRecord] = {}
    for raw_key, value in entries.items():
        if not isinstance(raw_key, str) or not isinstance(value, Mapping):
            continue
        parsed = _parse_record(raw_key, value)
        if parsed is not None:
            records[raw_key] = parsed
    return records


def _write_lifecycle_store_atomic(
    path: Path,
    records: Mapping[str, LifecycleRecord],
    *,
    now: datetime,
) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False

    payload = {
        "version": _LIFECYCLE_STORE_VERSION,
        "updated_at": _format_iso_utc(now),
        "entries": {k: records[k].to_dict() for k in sorted(records)},
    }
    tid = threading.get_ident()
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{tid}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
        return True
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def record_lifecycle_hits(
    path: Path,
    hits: Sequence[tuple[str, str, str]],
    *,
    now: datetime | None = None,
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
    lock_timeout_s: float = 0.05,
) -> bool:
    """Atomically increment hit counters and timestamps for recalled entries.

    Each hit tuple is ``(key, entry_id, kind)``. Never raises on I/O or lock failure.
    """
    deduped: list[tuple[str, str, str]] = []
    seen_keys: set[str] = set()
    for key, entry_id, kind in hits:
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append((key, entry_id, kind))
    if not deduped:
        return False

    current = _utc_now(now)
    now_iso = _format_iso_utc(current)
    lock_path = path.with_suffix(".lock")

    with _acquire_file_lock(lock_path, timeout_s=lock_timeout_s) as acquired:
        if not acquired:
            return False

        records = load_lifecycle_store(path)

        # Refresh consecutive_unused_days for existing entries so persisted data stays accurate.
        refreshed: dict[str, LifecycleRecord] = {}
        for key, rec in records.items():
            anchor = _parse_timestamp(rec.last_hit_at) or _parse_timestamp(rec.first_seen_at)
            unused = _days_between(anchor, current)
            status = rec.status
            if status == "active" and unused >= stale_after_days:
                status = "stale"
            refreshed[key] = LifecycleRecord(
                key=rec.key,
                entry_id=rec.entry_id,
                kind=rec.kind,
                hits=rec.hits,
                first_seen_at=rec.first_seen_at,
                last_hit_at=rec.last_hit_at,
                consecutive_unused_days=unused,
                status=status,
                deprecated_reason=rec.deprecated_reason,
            )

        for key, entry_id, kind in deduped:
            existing = refreshed.get(key)
            if existing is None:
                refreshed[key] = LifecycleRecord(
                    key=key,
                    entry_id=entry_id,
                    kind=kind,
                    hits=1,
                    first_seen_at=now_iso,
                    last_hit_at=now_iso,
                    consecutive_unused_days=0,
                    status="active",
                    deprecated_reason="",
                )
            else:
                next_status: LifecycleStatus = existing.status
                if next_status == "stale" and not existing.deprecated_reason:
                    next_status = "active"
                refreshed[key] = LifecycleRecord(
                    key=key,
                    entry_id=entry_id or existing.entry_id,
                    kind=kind or existing.kind,
                    hits=existing.hits + 1,
                    first_seen_at=existing.first_seen_at or now_iso,
                    last_hit_at=now_iso,
                    consecutive_unused_days=0,
                    status=next_status,
                    deprecated_reason=existing.deprecated_reason,
                )

        return _write_lifecycle_store_atomic(path, refreshed, now=current)


def resolve_entry_lifecycle(
    doc: CorpusDocument,
    record: LifecycleRecord | None,
    *,
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
    now: datetime | None = None,
) -> EntryLifecycleView:
    """Resolve effective lifecycle state for a corpus document without modifying Markdown."""
    current = _utc_now(now)
    hits = record.hits if record is not None else 0
    first_seen_at = record.first_seen_at if record is not None else ""
    last_hit_at = record.last_hit_at if record is not None else ""

    telemetry_anchor = _parse_timestamp(last_hit_at) or _parse_timestamp(first_seen_at)
    fm_anchor = _parse_timestamp(doc.fm_updated_at) if doc.fm_updated_at else None
    anchors = [ts for ts in (telemetry_anchor, fm_anchor) if ts is not None]
    if anchors:
        anchor: datetime | None = max(anchors)
    elif doc.mtime_epoch > 0.0:
        anchor = datetime.fromtimestamp(doc.mtime_epoch, tz=timezone.utc)
    else:
        anchor = None

    unused_days = _days_between(anchor, current)

    deprecated_reason = doc.deprecated_reason or (
        record.deprecated_reason if record is not None else ""
    )
    if not deprecated_reason and doc.superseded_by:
        deprecated_reason = f"superseded by {doc.superseded_by}"

    status: LifecycleStatus
    status_source: str
    reason = ""

    if doc.index_retired:
        status = "archived"
        status_source = "index_retired"
        reason = deprecated_reason or "listed under ## Retired in INDEX.md"
    elif doc.fm_status in _VALID_STATUSES:
        status = doc.fm_status  # type: ignore[assignment]
        status_source = "frontmatter"
        if status == "stale":
            reason = deprecated_reason or "frontmatter status: stale"
        elif status == "archived":
            reason = deprecated_reason or "frontmatter status: archived"
    elif doc.superseded_by:
        status = "archived"
        status_source = "frontmatter"
        reason = deprecated_reason or f"superseded by {doc.superseded_by}"
    elif record is not None and record.status == "archived":
        status = "archived"
        status_source = "telemetry"
        reason = deprecated_reason or "marked archived in local telemetry"
    elif record is not None and record.status == "stale" and record.deprecated_reason:
        status = "stale"
        status_source = "telemetry"
        reason = record.deprecated_reason
    elif unused_days >= max(1, stale_after_days):
        status = "stale"
        status_source = "auto_stale"
        if hits == 0:
            reason = f"unused {unused_days}d, 0 hits"
        else:
            reason = f"unused {unused_days}d since last hit ({hits} total hits)"
    else:
        status = "active"
        status_source = "active"

    return EntryLifecycleView(
        entry_id=doc.entry_id,
        kind=doc.kind,
        key=doc.key,
        title=doc.title,
        target=doc.target,
        section=doc.section,
        status=status,
        status_source=status_source,
        hits=hits,
        first_seen_at=first_seen_at,
        last_hit_at=last_hit_at,
        consecutive_unused_days=unused_days,
        superseded_by=doc.superseded_by,
        deprecated_reason=deprecated_reason,
        reason=reason,
    )


def build_lifecycle_map(
    docs: Sequence[CorpusDocument],
    records: Mapping[str, LifecycleRecord],
    *,
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
    now: datetime | None = None,
) -> dict[str, EntryLifecycleView]:
    """Compute effective lifecycle views keyed by canonical ``doc.key``."""
    current = _utc_now(now)
    return {
        doc.key: resolve_entry_lifecycle(
            doc,
            records.get(doc.key),
            stale_after_days=stale_after_days,
            now=current,
        )
        for doc in docs
    }


def collect_lifecycle_stats(
    config: KyMemConfig,
    *,
    stale_days: int | None = None,
    top_n: int = 10,
    now: datetime | None = None,
) -> LifecycleStatsReport:
    """Collect read-only hit statistics and lifecycle breakdown across the workspace."""
    from kymem.recall.corpus import load_corpus_documents

    current = _utc_now(now)
    threshold = max(1, stale_days if stale_days is not None else config.recall.stale_after_days)
    docs = load_corpus_documents(config.recall, include_retired=True)
    records = load_lifecycle_store(config.recall.lifecycle_stats_path)
    views = list(
        build_lifecycle_map(
            docs,
            records,
            stale_after_days=threshold,
            now=current,
        ).values()
    )

    counts = {"active": 0, "stale": 0, "archived": 0}
    never_hit_count = 0
    for view in views:
        counts[view.status] = counts.get(view.status, 0) + 1
        if view.hits == 0 and view.status != "archived":
            never_hit_count += 1

    limit = max(1, top_n)
    hottest = tuple(
        sorted(
            (v for v in views if v.hits > 0),
            key=lambda v: (-v.hits, v.consecutive_unused_days, v.key),
        )[:limit]
    )
    stale_entries = tuple(
        sorted(
            (v for v in views if v.status == "stale"),
            key=lambda v: (-v.consecutive_unused_days, v.hits, v.key),
        )
    )

    return LifecycleStatsReport(
        generated_at=_format_iso_utc(current),
        stats_path=str(config.recall.lifecycle_stats_path),
        stale_days_threshold=threshold,
        total=len(views),
        counts=counts,
        hottest=hottest,
        stale_entries=stale_entries,
        never_hit_count=never_hit_count,
    )


def collect_archive_candidates(
    config: KyMemConfig,
    *,
    stale_days: int | None = None,
    now: datetime | None = None,
) -> ArchiveCandidatesReport:
    """Collect read-only archival candidates for human review or dreaming pipelines."""
    report = collect_lifecycle_stats(
        config,
        stale_days=stale_days,
        now=now,
    )
    return ArchiveCandidatesReport(
        generated_at=report.generated_at,
        stats_path=report.stats_path,
        stale_days_threshold=report.stale_days_threshold,
        candidates=report.stale_entries,
    )


def format_stats_report(report: LifecycleStatsReport) -> str:
    """Format a LifecycleStatsReport as human-readable text."""
    lines = [
        f"KyMem Lifecycle Stats (stale threshold: {report.stale_days_threshold}d)",
        f"  Store:    {report.stats_path}",
        (
            f"  Summary:  total={report.total} | "
            f"active={report.counts.get('active', 0)} | "
            f"stale={report.counts.get('stale', 0)} | "
            f"archived={report.counts.get('archived', 0)} | "
            f"never_hit={report.never_hit_count}"
        ),
    ]
    if report.hottest:
        lines.append("")
        lines.append("Hottest entries:")
        for item in report.hottest:
            last_hit = item.last_hit_at or "never"
            lines.append(
                f"  - {item.entry_id} [{item.status}] hits={item.hits} "
                f"unused={item.consecutive_unused_days}d last_hit={last_hit} — {item.title}"
            )
    else:
        lines.append("")
        lines.append("Hottest entries: (none recorded yet)")

    if report.stale_entries:
        lines.append("")
        lines.append(f"Stale / long-unused entries ({len(report.stale_entries)}):")
        for item in report.stale_entries:
            why = f" ({item.reason})" if item.reason else ""
            lines.append(
                f"  - {item.entry_id} [{item.status_source}] hits={item.hits} "
                f"unused={item.consecutive_unused_days}d{why} — {item.title}"
            )
    else:
        lines.append("")
        lines.append("Stale / long-unused entries: (none)")

    return "\n".join(lines)


def format_archive_candidates_markdown(
    report: ArchiveCandidatesReport,
    *,
    workspace_dir: Path | None = None,
) -> str:
    """Render read-only archive candidates in Markdown checklist format."""
    lines = [
        "# KyMem Archive Candidates (Read-Only)",
        "",
        f"- Generated: `{report.generated_at}`",
        f"- Stale threshold: `{report.stale_days_threshold}` days",
        f"- Candidates: `{len(report.candidates)}`",
        "- Note: Review manually before updating Markdown frontmatter (`status: archived`) or moving to `## Retired`. Original files were not modified.",
        "",
    ]
    if not report.candidates:
        lines.append("_No archive candidates found under the current threshold._")
        return "\n".join(lines)

    for item in report.candidates:
        display_target = str(item.target)
        if workspace_dir is not None:
            try:
                display_target = str(item.target.resolve(strict=False).relative_to(workspace_dir.resolve(strict=False)))
            except ValueError:
                display_target = str(item.target)
        reason = item.reason or f"unused {item.consecutive_unused_days}d, {item.hits} hits"
        lines.append(
            f"- [ ] **{item.entry_id}** ({item.kind}) — {item.title} "
            f"| `{display_target}` | {reason}"
        )
    return "\n".join(lines)
