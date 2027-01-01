"""Verbatim error signature, hardware/CLI identifier, and exact-ID recall channel."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING

from kymem.recall.lexical import resolve_exact_ids

if TYPE_CHECKING:
    from kymem.config import RecallConfig
    from kymem.recall.corpus import CorpusDocument

# Shared libraries, config/script filenames, and versioned objects (e.g. libGL.so.1, config.toml)
_FILE_OR_LIB_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"[A-Za-z0-9_+-]+\.(?:so(?:\.[0-9]+)*|dll|dylib|whl|toml|yaml|yml|json|mjs|cjs|py|sh|service)"
    r"(?![A-Za-z0-9_.-])"
)

# Dotted API / exception paths with >=3 segments (e.g. torch.cuda.OutOfMemoryError)
_DOTTED_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){2,}(?![A-Za-z0-9_.-])"
)

# CamelCase exception / fault / error classes (e.g. ImportError, CUDAOutOfMemoryError)
_EXCEPTION_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9]*(?:Error|Exception|Fault|Failure|Timeout|Warning)\b"
)

# POSIX errno, signals, CUDA/NCCL error macros (e.g. ECONNREFUSED, EMFILE, SIGKILL)
_ERRNO_MACRO_RE = re.compile(
    r"\b(?:E[A-Z]{3,}[A-Z0-9_]*|SIG[A-Z0-9]{2,}|CUDA_ERROR_[A-Z0-9_]+|NCCL_[A-Z0-9_]+"
    r"|ERR_[A-Z0-9_]+|CERT_[A-Z0-9_]+|OOM_KILLED)\b"
)

# PCI / USB vendor:device hardware IDs (e.g. 10de:27b8)
_PCI_ID_RE = re.compile(r"(?<![0-9a-fA-F:])[0-9a-fA-F]{4}:[0-9a-fA-F]{4}(?![0-9a-fA-F:])")

# Hex error codes (e.g. 0x80070005)
_HEX_CODE_RE = re.compile(r"\b0x[0-9a-fA-F]{4,}\b")

# Long CLI flags (e.g. --ff-only, --no-cache-dir, --batch-size)
_CLI_FLAG_RE = re.compile(r"(?<![A-Za-z0-9-])--[a-z][a-z0-9-]{2,}\b")
_TRIVIAL_CLI_FLAGS = frozenset({"--help", "--version", "--json", "--verbose", "--quiet", "--debug"})

# Uppercase environment / config constants (e.g. HTTP_PROXY, LD_LIBRARY_PATH, CUDA_VISIBLE_DEVICES)
_ENV_VAR_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:_[A-Z0-9]{2,})+\b")

# HTTP error status codes (4xx/5xx) excluding numeric measurements like "500 chars" or "400ms"
_HTTP_STATUS_RE = re.compile(
    r"(?<![A-Za-z0-9._:/-])"
    r"(400|401|403|404|408|409|413|422|429|500|502|503|504)"
    r"(?![A-Za-z0-9._:/-])"
    r"(?!\s*(?:ms|sec|secs|s|kb|mb|gb|tb|px|chars|char|bytes|byte|lines|rows|steps|epochs|items|files|tokens|ports|days|hours|mins)\b)",
    re.IGNORECASE,
)

# Common HTTP/error context cues for standalone status codes in documents
_UNIT_AFTER_NUM_RE = re.compile(
    r"^\s*(?:ms|sec|secs|s|kb|mb|gb|tb|px|chars|char|bytes|byte|lines|rows|steps|epochs|items|files|tokens)\b",
    re.IGNORECASE,
)

# Generic false-positive uppercase words that match _ERRNO_MACRO_RE shape
_ERRNO_IGNORE = frozenset({"EXIT", "ELSE", "EXEC", "EVAL", "ENUM", "EDIT", "ECHO", "ENVS", "EXPR", "EACH"})

_MAX_SIG_QUERY_CHARS = 4096
DEFAULT_MAX_SIGNATURES = 32


@dataclass(frozen=True, slots=True)
class ExtractedSignature:
    """Single verbatim signature extracted from a user query."""

    value: str
    category: str
    weight: float


@dataclass(frozen=True, slots=True)
class SignatureHit:
    """Document match produced by the verbatim signature / exact-ID channel."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    score: float
    matched_signatures: tuple[str, ...]
    exact_id: bool = False
    inline: bool = True
    allow_refresh: bool = True


def extract_signatures(
    text: str,
    *,
    max_signatures: int = DEFAULT_MAX_SIGNATURES,
) -> list[ExtractedSignature]:
    """Extract verbatim error signatures, library/file names, hardware IDs, flags, and env vars."""
    if not text.strip():
        return []

    bounded = (
        f"{text[-1024:]}\n{text[:3072]}"
        if len(text) > _MAX_SIG_QUERY_CHARS
        else text
    )

    found: list[ExtractedSignature] = []
    seen_lower: set[str] = set()

    def _add(raw_value: str, category: str, weight: float) -> None:
        key = raw_value.lower()
        if key in seen_lower:
            return
        seen_lower.add(key)
        found.append(ExtractedSignature(value=raw_value, category=category, weight=weight))

    for match in _FILE_OR_LIB_RE.finditer(bounded):
        val = match.group(0)
        is_shared_lib = ".so" in val.lower() or val.lower().endswith((".dll", ".dylib"))
        _add(val, "file_or_lib", 1.65 if is_shared_lib else 1.35)

    for match in _PCI_ID_RE.finditer(bounded):
        _add(match.group(0), "hardware_id", 1.7)

    for match in _HEX_CODE_RE.finditer(bounded):
        _add(match.group(0), "hex_code", 1.5)

    for match in _DOTTED_SYMBOL_RE.finditer(bounded):
        _add(match.group(0), "dotted_symbol", 1.5)

    for match in _EXCEPTION_RE.finditer(bounded):
        _add(match.group(0), "exception", 1.4)

    for match in _ERRNO_MACRO_RE.finditer(bounded):
        val = match.group(0)
        if val not in _ERRNO_IGNORE:
            _add(val, "errno_macro", 1.5)

    for match in _ENV_VAR_RE.finditer(bounded):
        _add(match.group(0), "env_var", 1.35)

    for match in _CLI_FLAG_RE.finditer(bounded):
        val = match.group(0)
        if val.lower() not in _TRIVIAL_CLI_FLAGS:
            _add(val, "cli_flag", 1.25)

    for match in _HTTP_STATUS_RE.finditer(bounded):
        _add(match.group(1), "http_status", 1.2)

    if max_signatures > 0 and len(found) > max_signatures:
        found.sort(key=lambda item: -item.weight)
        found = found[:max_signatures]

    return found


def _compile_signature_pattern(sig: ExtractedSignature) -> re.Pattern[str]:
    escaped = re.escape(sig.value)
    if sig.category == "http_status":
        return re.compile(rf"(?<![A-Za-z0-9._:/-]){escaped}(?![A-Za-z0-9._:/-])")
    if sig.category == "cli_flag":
        return re.compile(rf"(?<![A-Za-z0-9-]){escaped}(?![A-Za-z0-9-])", re.IGNORECASE)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


def _signature_matches_text(
    sig: ExtractedSignature,
    pattern: re.Pattern[str],
    text: str,
    *,
    sig_lower: str | None = None,
    text_lower: str | None = None,
) -> bool:
    """Match a verbatim signature with non-alphanumeric boundary discipline."""
    if not text:
        return False
    needle = sig.value.lower() if sig_lower is None else sig_lower
    haystack_lower = text.lower() if text_lower is None else text_lower
    if needle not in haystack_lower:
        return False
    if sig.category == "http_status":
        for m in pattern.finditer(text):
            tail = text[m.end() : m.end() + 16]
            if not _UNIT_AFTER_NUM_RE.match(tail):
                return True
        return False
    return bool(pattern.search(text))


def search_signatures(
    query: str,
    docs: Sequence[CorpusDocument],
    recall_cfg: RecallConfig,
    *,
    limit: int = 6,
) -> list[SignatureHit]:
    """Match explicit knowledge IDs and verbatim error/code/hardware signatures."""
    hits: list[SignatureHit] = []
    seen_keys: set[str] = set()
    seen_ids: set[str] = set()

    # 1. Explicit knowledge IDs (L-*, C-*, R-*, P-*) take highest priority.
    for exact in resolve_exact_ids(query, recall_cfg):
        if exact.key in seen_keys or exact.entry_id in seen_ids:
            continue
        seen_keys.add(exact.key)
        seen_ids.add(exact.entry_id)
        hits.append(
            SignatureHit(
                entry_id=exact.entry_id,
                kind=exact.kind,
                key=exact.key,
                title=exact.title,
                target=exact.target,
                score=10.0,
                matched_signatures=(exact.entry_id,),
                exact_id=True,
                inline=exact.inline,
                allow_refresh=True,
            )
        )

    # 2. Verbatim technical/error signatures across metadata and body.
    sigs = extract_signatures(query)
    if not sigs or not docs:
        return hits[:limit]

    compiled = [(sig, sig.value.lower(), _compile_signature_pattern(sig)) for sig in sigs]
    scored: list[tuple[float, str, CorpusDocument, list[str]]] = []
    for doc in docs:
        if doc.key in seen_keys or doc.entry_id in seen_ids:
            continue
        meta_text = f"{doc.entry_id} {doc.title} {' '.join(doc.tags)} {doc.section}"
        meta_lower = meta_text.lower()
        body_lower = doc.body.lower() if doc.body else ""
        total_score = 0.0
        matched: list[str] = []

        for sig, sig_lower, pattern in compiled:
            in_meta = _signature_matches_text(
                sig,
                pattern,
                meta_text,
                sig_lower=sig_lower,
                text_lower=meta_lower,
            )
            in_body = (
                _signature_matches_text(
                    sig,
                    pattern,
                    doc.body,
                    sig_lower=sig_lower,
                    text_lower=body_lower,
                )
                if doc.body
                else False
            )
            if in_meta:
                total_score += 3.0 * sig.weight
                matched.append(sig.value)
            elif in_body:
                total_score += 2.0 * sig.weight
                matched.append(sig.value)

        if matched:
            scored.append((round(total_score, 4), doc.key, doc, matched))

    scored.sort(key=lambda item: (-item[0], item[1]))
    for score, _key, doc, matched in scored:
        if len(hits) >= limit:
            break
        hits.append(
            SignatureHit(
                entry_id=doc.entry_id,
                kind=doc.kind,
                key=doc.key,
                title=doc.title,
                target=doc.target,
                score=score,
                matched_signatures=tuple(matched),
                exact_id=False,
                inline=True,
                allow_refresh=True,
            )
        )

    return hits[:limit]
