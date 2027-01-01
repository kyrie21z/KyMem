"""Lightweight Markdown corpus loader with mtime-validated body & BM25 term caching."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from kymem.config import RecallConfig
from kymem.recall.lexical import IndexEntry, build_doc_bm25_fields, parse_index_entries
from kymem.recall.preview import strip_frontmatter

DEFAULT_MAX_BODY_CHARS = 2400
_CACHE_FILENAME = "hybrid_corpus_cache.json"
_CACHE_VERSION = 2


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """In-memory representation of one active Markdown knowledge entry."""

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

    @property
    def mmr_text(self) -> str:
        """Combined text used for lexical similarity during MMR deduplication."""
        parts = [self.title, " ".join(self.tags), self.section, self.body[:800]]
        return " ".join(p for p in parts if p)


def _meta_fingerprint(entry: IndexEntry, max_body_chars: int) -> str:
    raw = f"{entry.entry_id}|{entry.title}|{','.join(entry.tags)}|{entry.section}|{max_body_chars}"
    return hashlib.blake2b(raw.encode("utf-8", errors="replace"), digest_size=8).hexdigest()


def _load_body_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != _CACHE_VERSION:
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    valid: dict[str, dict[str, Any]] = {}
    for k, v in entries.items():
        if (
            isinstance(v, dict)
            and isinstance(v.get("mtime_ns"), int)
            and isinstance(v.get("size"), int)
            and isinstance(v.get("meta_fp"), str)
            and isinstance(v.get("body"), str)
            and isinstance(v.get("tf"), dict)
            and isinstance(v.get("doc_len"), (int, float))
            and isinstance(v.get("meta_terms"), list)
            and isinstance(v.get("tag_terms"), list)
        ):
            valid[str(k)] = v
    return valid


def _save_body_cache(cache_path: Path, entries: dict[str, dict[str, Any]]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
        payload = {"version": _CACHE_VERSION, "entries": entries}
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, cache_path)
    except OSError:
        return


def _read_body_excerpt(path: Path, *, max_body_chars: int) -> str:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    _, body = strip_frontmatter(raw)
    if len(body) <= max_body_chars:
        return body
    return body[:max_body_chars]


def _load_entries_with_bodies(
    entries: list[IndexEntry],
    *,
    cache_path: Path | None,
    max_body_chars: int,
) -> list[CorpusDocument]:
    cached = _load_body_cache(cache_path) if cache_path is not None else {}
    updated_cache: dict[str, dict[str, Any]] = {}
    dirty = False
    docs: list[CorpusDocument] = []

    for entry in entries:
        target_key = str(entry.target)
        meta_fp = _meta_fingerprint(entry, max_body_chars)
        try:
            st = entry.target.stat()
            mtime_ns = st.st_mtime_ns
            size = st.st_size
        except OSError:
            mtime_ns = -1
            size = -1

        hit = cached.get(target_key)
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
            updated_cache[target_key] = hit
        else:
            body = (
                _read_body_excerpt(entry.target, max_body_chars=max_body_chars)
                if mtime_ns >= 0
                else ""
            )
            tf, doc_len, meta_terms_set, tag_terms_set = build_doc_bm25_fields(
                entry_id=entry.entry_id,
                title=entry.title,
                tags=entry.tags,
                section=entry.section,
                body=body,
            )
            meta_terms = frozenset(meta_terms_set)
            tag_terms = frozenset(tag_terms_set)
            updated_cache[target_key] = {
                "mtime_ns": mtime_ns,
                "size": size,
                "meta_fp": meta_fp,
                "body": body,
                "tf": tf,
                "doc_len": doc_len,
                "meta_terms": sorted(meta_terms),
                "tag_terms": sorted(tag_terms),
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
            )
        )

    if cache_path is not None and (dirty or set(updated_cache) != set(cached)):
        _save_body_cache(cache_path, updated_cache)

    return docs


def load_corpus_documents(
    recall_cfg: RecallConfig,
    *,
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
    use_cache: bool = True,
) -> list[CorpusDocument]:
    """Load active lessons (stopping at Retired) and reference cards as corpus documents."""
    entries: list[IndexEntry] = []
    entries.extend(
        parse_index_entries(
            recall_cfg.lessons_dir / "INDEX.md",
            kind="lesson",
            stop_at_retired=True,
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
