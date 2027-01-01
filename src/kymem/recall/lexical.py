"""Lexical index search, exact ID resolution, and input skip filters for KyMem recall."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from kymem.config import RecallConfig

_LEADING_WRAPPER_RE = (
    r"^\s*"
    r"(?:<USER_REQUEST>\s*)?"
    r"(?:<t3_code_instructions>.*?</t3_code_instructions>\s*)?"
    r"(?:<user_request>\s*)?"
)

_BUILTIN_SKIP_PREFIXES: tuple[str, ...] = (
    "[T3 Code:",
    "The thread you launched,",
    "Delegated task ",
)

_TRIVIAL_TRAILING_RE = re.compile(r"[.!?,。！？，\s]+$")

TRIVIAL_EXACT: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "ok",
        "okay",
        "go",
        "yes",
        "no",
        "y",
        "n",
        "thanks",
        "thank you",
        "thx",
        "continue",
        "done",
        "good",
        "nice",
        "好的",
        "好",
        "继续",
        "行",
        "可以",
        "收到",
        "谢谢",
        "嗯",
        "在吗",
        "你好",
        "对",
        "是的",
    }
)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}|[\u4e00-\u9fff]{2,}", re.IGNORECASE)
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "how",
        "why",
        "can",
        "could",
        "should",
        "would",
        "will",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "not",
        "but",
        "all",
        "any",
        "into",
        "onto",
        "about",
        "after",
        "before",
        "then",
        "than",
        "just",
        "also",
        "please",
        "help",
        "need",
        "want",
        "make",
        "check",
        "look",
        "show",
        "tell",
        "give",
        "use",
        "using",
        "used",
        "file",
        "files",
        "code",
        "一下",
        "一个",
        "这个",
        "那个",
        "什么",
        "怎么",
        "为什么",
        "可以",
        "需要",
        "帮我",
        "看看",
        "现在",
        "如果",
        "已经",
        "因为",
        "所以",
        "然后",
        "或者",
        "但是",
        "我们",
        "你们",
        "他们",
    }
)

INDEX_LINE_RE = re.compile(
    r"^- \[([^\]]+)\]\(([^)]+)\) — (.+?)(?: `\[([^\]]*)\]`)?(?: \[local-only\])?$"
)

_LESSON_ID_RE = re.compile(r"\bL-\d{8}-[a-z0-9-]+\b")
_RECORD_ID_RE = re.compile(r"\bR-[A-Z0-9]+(?:-[A-Z0-9]+)+\b")
_PHILOSOPHY_ID_RE = re.compile(r"\bP-[a-z0-9-]+\b")
_CARD_ID_RE = re.compile(r"\bC-[a-z0-9-]+\b")


@dataclass(frozen=True, slots=True)
class IndexEntry:
    """Single parsed row from a Markdown INDEX.md file."""

    entry_id: str
    kind: str
    key: str
    section: str
    title: str
    tags: tuple[str, ...]
    target: Path


@dataclass(frozen=True, slots=True)
class LexicalHit:
    """Ranked match returned by lexical index search or exact ID lookup."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    score: float
    tag: str
    inline: bool = True
    allow_refresh: bool = False


def is_trivial_input(
    text: str,
    *,
    extra_skip_prefixes: Sequence[str] = (),
) -> bool:
    """Return True if the prompt should skip knowledge retrieval."""
    stripped = text.strip()
    if not stripped:
        return True

    prefixes = (*_BUILTIN_SKIP_PREFIXES, *(p for p in extra_skip_prefixes if p))
    if prefixes:
        escaped = "|".join(re.escape(p) for p in prefixes)
        pattern = re.compile(f"{_LEADING_WRAPPER_RE}(?:{escaped})", re.DOTALL)
        if pattern.match(stripped):
            return True

    cleaned = _TRIVIAL_TRAILING_RE.sub("", stripped).casefold()
    if cleaned in TRIVIAL_EXACT:
        return True

    if stripped.startswith("/") and len(stripped.split()) == 1:
        return True

    if len(stripped) < 6 and not re.search(r"[/\\._-]", stripped):
        return True

    return False


def tokenize(text: str) -> list[str]:
    """Extract deduplicated lowercase search tokens (ASCII words + CJK runs)."""
    seen: set[str] = set()
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text):
        token = match.group(0).lower()
        if token in STOPWORDS or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def term_in_text(term: str, haystack_lower: str, ascii_words: set[str]) -> bool:
    """Match a single token with ASCII word-boundary discipline and CJK substring matching."""
    if term.isascii():
        if ("-" in term or "_" in term) and len(term) >= 4:
            return term in haystack_lower
        return term in ascii_words
    return term in haystack_lower


def parse_index_entries(
    index_path: Path,
    *,
    kind: str,
    stop_at_retired: bool = False,
) -> list[IndexEntry]:
    """Parse Markdown bullet entries from a lessons or references INDEX.md file."""
    if not index_path.is_file():
        return []
    try:
        raw_text = index_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    key_prefix = "lesson" if kind == "lesson" else "card"
    base_dir = index_path.parent
    section = ""
    entries: list[IndexEntry] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            heading = line[3:].strip()
            if stop_at_retired and heading.lower().startswith("retired"):
                break
            section = heading
            continue
        match = INDEX_LINE_RE.match(line)
        if not match:
            continue
        entry_id, rel_target, title, raw_tags = match.groups()
        tags = tuple(
            t.strip().lower() for t in (raw_tags or "").split(",") if t.strip()
        )
        target = (base_dir / rel_target).resolve(strict=False)
        entries.append(
            IndexEntry(
                entry_id=entry_id.strip(),
                kind=kind,
                key=f"{key_prefix}:{entry_id.strip()}",
                section=section,
                title=title.strip(),
                tags=tags,
                target=target,
            )
        )
    return entries


def search_index_lexical(
    index_path: Path,
    *,
    kind: str,
    query: str,
    project_slug: str | None = None,
    limit: int = 2,
    stop_at_retired: bool = False,
    tag_label: str | None = None,
    require_min_match: bool = True,
) -> list[LexicalHit]:
    """Score entries in INDEX.md against query tokens using word-boundary rules."""
    tokens = tokenize(query)
    if not tokens:
        return []

    entries = parse_index_entries(
        index_path,
        kind=kind,
        stop_at_retired=stop_at_retired,
    )
    if not entries:
        return []

    resolved_tag = tag_label or ("local-lesson" if kind == "lesson" else "local-ref")
    scored: list[tuple[float, str, IndexEntry]] = []

    for entry in entries:
        haystack = f"{entry.entry_id} {entry.title} {' '.join(entry.tags)} {entry.section}".lower()
        ascii_words = set(_ASCII_WORD_RE.findall(haystack))
        tag_words: set[str] = set()
        for t in entry.tags:
            tag_words.add(t)
            tag_words.update(_ASCII_WORD_RE.findall(t))

        matched = 0
        tag_boost = 0
        for tok in tokens:
            if term_in_text(tok, haystack, ascii_words):
                matched += 1
            if term_in_text(tok, " ".join(entry.tags), tag_words):
                tag_boost += 1

        if require_min_match:
            if matched < 2 and tag_boost < 1:
                continue
        elif matched < 1 and tag_boost < 1:
            continue

        score = float(matched) + 0.5 * float(tag_boost)
        if project_slug and entry.section and entry.section.casefold() in project_slug.casefold():
            score += 0.3
        scored.append((score, entry.key, entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[LexicalHit] = []
    for score, _key, entry in scored[:limit]:
        results.append(
            LexicalHit(
                entry_id=entry.entry_id,
                kind=entry.kind,
                key=entry.key,
                title=entry.title,
                target=entry.target,
                score=round(score, 4),
                tag=resolved_tag,
                inline=(entry.kind == "lesson"),
                allow_refresh=False,
            )
        )
    return results


def resolve_exact_ids(text: str, recall_cfg: RecallConfig) -> list[LexicalHit]:
    """Resolve explicit knowledge IDs (L-*, C-*, R-*, P-*) mentioned verbatim in prompt."""
    hits: list[LexicalHit] = []
    seen: set[str] = set()

    for lesson_id in _LESSON_ID_RE.findall(text):
        key = f"lesson:{lesson_id}"
        if key in seen:
            continue
        candidate = recall_cfg.lessons_dir / f"{lesson_id}.md"
        if candidate.is_file():
            seen.add(key)
            hits.append(
                LexicalHit(
                    entry_id=lesson_id,
                    kind="lesson",
                    key=key,
                    title=lesson_id,
                    target=candidate,
                    score=1.0,
                    tag="exact-id",
                    inline=True,
                    allow_refresh=True,
                )
            )

    for card_id in _CARD_ID_RE.findall(text):
        key = f"card:{card_id}"
        if key in seen:
            continue
        candidate = recall_cfg.references_dir / f"{card_id}.md"
        if not candidate.is_file():
            matches = sorted(recall_cfg.references_dir.glob(f"{card_id}*.md"))
            candidate = matches[0] if matches else candidate
        if candidate.is_file():
            seen.add(key)
            hits.append(
                LexicalHit(
                    entry_id=card_id,
                    kind="ref",
                    key=key,
                    title=card_id,
                    target=candidate,
                    score=1.0,
                    tag="exact-id",
                    inline=True,
                    allow_refresh=True,
                )
            )

    records_dir = recall_cfg.exact_id_dirs.get("R")
    if records_dir is not None and records_dir.is_dir():
        for rec_id in _RECORD_ID_RE.findall(text):
            key = f"record:{rec_id}"
            if key in seen:
                continue
            matches = sorted(records_dir.glob(f"{rec_id}*.md"))
            if matches:
                seen.add(key)
                hits.append(
                    LexicalHit(
                        entry_id=rec_id,
                        kind="record",
                        key=key,
                        title=rec_id,
                        target=matches[0],
                        score=1.0,
                        tag="exact-id",
                        inline=False,
                        allow_refresh=True,
                    )
                )

    phil_dir = recall_cfg.exact_id_dirs.get("P")
    if phil_dir is not None and phil_dir.is_dir():
        for phil_id in _PHILOSOPHY_ID_RE.findall(text):
            key = f"philosophy:{phil_id}"
            if key in seen:
                continue
            candidate = phil_dir / f"{phil_id}.md"
            if not candidate.is_file():
                matches = sorted(phil_dir.glob(f"{phil_id}*.md"))
                candidate = matches[0] if matches else candidate
            if candidate.is_file():
                seen.add(key)
                hits.append(
                    LexicalHit(
                        entry_id=phil_id,
                        kind="philosophy",
                        key=key,
                        title=phil_id,
                        target=candidate,
                        score=1.0,
                        tag="exact-id",
                        inline=False,
                        allow_refresh=True,
                    )
                )

    return hits
