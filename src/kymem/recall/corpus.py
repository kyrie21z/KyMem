"""Lightweight Markdown corpus loader with mtime-validated body & BM25 term caching."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kymem.recall.lexical import IndexEntry, build_doc_bm25_fields, parse_index_entries
from kymem.recall.lifecycle import parse_frontmatter_lifecycle
from kymem.recall.preview import strip_frontmatter

if TYPE_CHECKING:
    from kymem.config import RecallConfig

DEFAULT_MAX_BODY_CHARS = 900
_CACHE_FILENAME = "hybrid_corpus_cache.json"
_CACHE_VERSION = 5


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """In-memory representation of one Markdown knowledge entry."""

    entry_id: str
    kind: str
    key: str
    section: str
    title: str
    tags: tuple[str, ...]
    target: Path
    body: str = ""
    tf: Mapping[str, float] | None = None
    doc_len: float = 0.0
    meta_terms: frozenset[str] | None = None
    tag_terms: frozenset[str] | None = None
    fm_status: str = ""
    superseded_by: str = ""
    deprecated_reason: str = ""
    fm_updated_at: str = ""
    index_retired: bool = False
    mtime_epoch: float = 0.0

    @property
    def mmr_text(self) -> str:
        """Combined text used for lexical similarity during MMR deduplication."""
        parts = [self.title, " ".join(self.tags), self.section, self.body[:800]]
        return " ".join(p for p in parts if p)


def _meta_fingerprint(entry: IndexEntry, max_body_chars: int) -> str:
    return f"{entry.entry_id}|{entry.title}|{','.join(entry.tags)}|{entry.section}|{max_body_chars}"


def _load_body_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != _CACHE_VERSION:
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    return {
        str(k): v
        for k, v in entries.items()
        if isinstance(v, dict)
        and isinstance(v.get("mtime_ns"), int)
        and isinstance(v.get("size"), int)
        and isinstance(v.get("meta_fp"), str)
        and isinstance(v.get("body"), str)
        and isinstance(v.get("tf"), dict)
        and isinstance(v.get("doc_len"), (int, float))
        and isinstance(v.get("meta_terms"), list)
        and isinstance(v.get("tag_terms"), list)
        and isinstance(v.get("fm_status"), str)
        and isinstance(v.get("superseded_by"), str)
        and isinstance(v.get("deprecated_reason"), str)
        and isinstance(v.get("fm_updated_at"), str)
    }


def _save_body_cache(cache_path: Path, entries: dict[str, dict[str, Any]]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        payload = {"version": _CACHE_VERSION, "entries": entries}
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
    except OSError:
        return


def _read_body_and_frontmatter(
    path: Path, *, max_body_chars: int
) -> tuple[str, str, str, str, str]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "", "", "", "", ""
    fm_raw, body = strip_frontmatter(raw)
    fm = parse_frontmatter_lifecycle(fm_raw)
    excerpt = body if len(body) <= max_body_chars else body[:max_body_chars]
    return (
        excerpt,
        fm.status or "",
        fm.superseded_by,
        fm.deprecated_reason,
        fm.updated_at,
    )


def _load_entries_with_bodies(
    entries: list[IndexEntry],
    *,
    cache_path: Path | None,
    max_body_chars: int,
) -> list[CorpusDocument]:
    cached = _load_body_cache(cache_path) if cache_path is not None else {}
    updated_cache: dict[str, dict[str, Any]] = dict(cached)
    dirty = False
    docs: list[CorpusDocument] = []

    for entry in entries:
        cache_key = entry.key
        meta_fp = _meta_fingerprint(entry, max_body_chars)
        try:
            st = entry.target.stat()
            mtime_ns = st.st_mtime_ns
            size = st.st_size
            mtime_epoch = float(st.st_mtime)
        except OSError:
            mtime_ns = -1
            size = -1
            mtime_epoch = 0.0

        hit = cached.get(cache_key)
        if (
            hit is not None
            and hit["mtime_ns"] == mtime_ns
            and hit["size"] == size
            and hit["meta_fp"] == meta_fp
        ):
            body = hit["body"]
            tf = hit["tf"]
            doc_len = float(hit["doc_len"])
            meta_terms = frozenset(hit["meta_terms"])
            tag_terms = frozenset(hit["tag_terms"])
            fm_status = hit["fm_status"]
            superseded_by = hit["superseded_by"]
            deprecated_reason = hit["deprecated_reason"]
            fm_updated_at = hit["fm_updated_at"]
            updated_cache[cache_key] = hit
        else:
            if mtime_ns >= 0:
                (
                    body,
                    fm_status,
                    superseded_by,
                    deprecated_reason,
                    fm_updated_at,
                ) = _read_body_and_frontmatter(
                    entry.target, max_body_chars=max_body_chars
                )
            else:
                body = ""
                fm_status = ""
                superseded_by = ""
                deprecated_reason = ""
                fm_updated_at = ""
            tf, doc_len, meta_terms_set, tag_terms_set = build_doc_bm25_fields(
                entry_id=entry.entry_id,
                title=entry.title,
                tags=entry.tags,
                section=entry.section,
                body=body,
            )
            meta_terms = frozenset(meta_terms_set)
            tag_terms = frozenset(tag_terms_set)
            updated_cache[cache_key] = {
                "mtime_ns": mtime_ns,
                "size": size,
                "meta_fp": meta_fp,
                "body": body,
                "tf": tf,
                "doc_len": doc_len,
                "meta_terms": list(meta_terms),
                "tag_terms": list(tag_terms),
                "fm_status": fm_status,
                "superseded_by": superseded_by,
                "deprecated_reason": deprecated_reason,
                "fm_updated_at": fm_updated_at,
            }
            dirty = True

        docs.append(
            CorpusDocument(
                entry_id=entry.entry_id,
                kind=entry.kind,
                key=entry.key,
                section=entry.section,
                title=entry.title,
                tags=entry.tags,
                target=entry.target,
                body=body,
                tf=tf,
                doc_len=doc_len,
                meta_terms=meta_terms,
                tag_terms=tag_terms,
                fm_status=fm_status,
                superseded_by=superseded_by,
                deprecated_reason=deprecated_reason,
                fm_updated_at=fm_updated_at,
                index_retired=entry.retired,
                mtime_epoch=mtime_epoch,
            )
        )

    if cache_path is not None and dirty:
        _save_body_cache(cache_path, updated_cache)

    return docs


def load_corpus_documents(
    recall_cfg: RecallConfig,
    *,
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
    use_cache: bool = True,
    include_retired: bool = False,
) -> list[CorpusDocument]:
    """Load lessons and reference cards as corpus documents."""
    entries: list[IndexEntry] = []
    entries.extend(
        parse_index_entries(
            recall_cfg.lessons_dir / "INDEX.md",
            kind="lesson",
            stop_at_retired=not include_retired,
        )
    )
    entries.extend(
        parse_index_entries(
            recall_cfg.references_dir / "INDEX.md",
            kind="ref",
            stop_at_retired=False,
        )
    )
    if not entries:
        return []

    cache_path = (recall_cfg.state_dir / _CACHE_FILENAME) if use_cache else None
    return _load_entries_with_bodies(
        entries,
        cache_path=cache_path,
        max_body_chars=max_body_chars,
    )
