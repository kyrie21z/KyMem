"""Local-first hybrid recall engine (BGE UDS + BM25 lexical + signatures + RRF/MMR)."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CorpusDocument": ("kymem.recall.corpus", "CorpusDocument"),
    "load_corpus_documents": ("kymem.recall.corpus", "load_corpus_documents"),
    "ChannelCandidate": ("kymem.recall.fusion", "ChannelCandidate"),
    "FusedCandidate": ("kymem.recall.fusion", "FusedCandidate"),
    "fuse_rrf": ("kymem.recall.fusion", "fuse_rrf"),
    "select_mmr": ("kymem.recall.fusion", "select_mmr"),
    "RecallEngine": ("kymem.recall.hook", "RecallEngine"),
    "SearchHit": ("kymem.recall.hook", "SearchHit"),
    "SearchResponse": ("kymem.recall.hook", "SearchResponse"),
    "detect_client": ("kymem.recall.hook", "detect_client"),
    "detect_project": ("kymem.recall.hook", "detect_project"),
    "run_hook_stdin": ("kymem.recall.hook", "run_hook_stdin"),
    "is_system_noise": ("kymem.recall.lexical", "is_system_noise"),
    "is_trivial_input": ("kymem.recall.lexical", "is_trivial_input"),
    "search_bm25": ("kymem.recall.lexical", "search_bm25"),
    "tokenize_bm25": ("kymem.recall.lexical", "tokenize_bm25"),
    "ExtractedSignature": ("kymem.recall.signature", "ExtractedSignature"),
    "SignatureHit": ("kymem.recall.signature", "SignatureHit"),
    "extract_signatures": ("kymem.recall.signature", "extract_signatures"),
    "search_signatures": ("kymem.recall.signature", "search_signatures"),
    "ArchiveCandidatesReport": ("kymem.recall.lifecycle", "ArchiveCandidatesReport"),
    "EntryLifecycleView": ("kymem.recall.lifecycle", "EntryLifecycleView"),
    "FrontmatterLifecycle": ("kymem.recall.lifecycle", "FrontmatterLifecycle"),
    "LifecycleRecord": ("kymem.recall.lifecycle", "LifecycleRecord"),
    "LifecycleStatsReport": ("kymem.recall.lifecycle", "LifecycleStatsReport"),
    "collect_archive_candidates": ("kymem.recall.lifecycle", "collect_archive_candidates"),
    "collect_lifecycle_stats": ("kymem.recall.lifecycle", "collect_lifecycle_stats"),
    "load_lifecycle_store": ("kymem.recall.lifecycle", "load_lifecycle_store"),
    "parse_frontmatter_lifecycle": ("kymem.recall.lifecycle", "parse_frontmatter_lifecycle"),
    "record_lifecycle_hits": ("kymem.recall.lifecycle", "record_lifecycle_hits"),
}


def bundled_daemon_path() -> Path:
    """Return the absolute path to the bundled Node.js BGE recall daemon script."""
    return Path(__file__).resolve().parent / "daemon.mjs"


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = ["bundled_daemon_path", *_LAZY_EXPORTS]
