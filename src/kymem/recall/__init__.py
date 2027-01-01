"""Local-first hybrid recall engine (BGE UDS + BM25 lexical + signatures + RRF/MMR)."""

from __future__ import annotations

from pathlib import Path

from kymem.recall.corpus import CorpusDocument, load_corpus_documents
from kymem.recall.fusion import ChannelCandidate, FusedCandidate, fuse_rrf, select_mmr
from kymem.recall.hook import (
    RecallEngine,
    SearchHit,
    SearchResponse,
    detect_client,
    detect_project,
    run_hook_stdin,
)
from kymem.recall.lexical import (
    is_system_noise,
    is_trivial_input,
    search_bm25,
    tokenize_bm25,
)
from kymem.recall.signature import ExtractedSignature, SignatureHit, extract_signatures, search_signatures


def bundled_daemon_path() -> Path:
    """Return the absolute path to the bundled Node.js BGE recall daemon script."""
    return Path(__file__).resolve().parent / "daemon.mjs"


__all__ = [
    "ChannelCandidate",
    "CorpusDocument",
    "ExtractedSignature",
    "FusedCandidate",
    "RecallEngine",
    "SearchHit",
    "SearchResponse",
    "SignatureHit",
    "bundled_daemon_path",
    "detect_client",
    "detect_project",
    "extract_signatures",
    "fuse_rrf",
    "is_system_noise",
    "is_trivial_input",
    "load_corpus_documents",
    "run_hook_stdin",
    "search_bm25",
    "search_signatures",
    "select_mmr",
    "tokenize_bm25",
]
