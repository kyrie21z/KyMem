"""Lexical BM25 index search (CJK 2-gram + code identifiers), exact ID resolution, and noise filters."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Protocol

    from kymem.config import RecallConfig

    class _SearchableDoc(Protocol):
        entry_id: str
        kind: str
        key: str
        section: str
        title: str
        tags: tuple[str, ...]
        target: Path
        body: str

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
    "[交付回执]",
    "[KB Hook]",
    "[KB PreInvocation Hook]",
    "[KB Session Hook]",
    "[KB Active State]",
    "[KB Recitation Pulse]",
    "<SYSTEM_MESSAGE>",
    "<system-reminder>",
    "[System Notification]",
    "[cron:",
    "Heartbeat:",
    "Subagent finished:",
    "Task completed:",
)

_TRIVIAL_TRAILING_RE = re.compile(r"[.!?,。！？，\s]+$")
_TRIVIAL_SPLIT_RE = re.compile(r"[,!?;，。！？；\s]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_MAX_BM25_QUERY_CHARS = 4096
_MAX_BM25_QUERY_TERMS = 64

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
        "ping",
        "pong",
        "lgtm",
        "ack",
        "roger",
        "got it",
        "sounds good",
        "makes sense",
        "no problem",
        "bye",
        "goodbye",
        "morning",
        "good morning",
        "good night",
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
        "收到谢谢",
        "好的谢谢",
        "明白了",
        "知道了",
        "没问题",
        "辛苦了",
        "早安",
        "晚安",
        "再见",
        "拜拜",
        "哈哈",
        "哈哈哈",
        "哈哈哈哈",
        "嗯嗯",
        "哦哦",
        "行吧",
        "好嘞",
    }
)

# Kept for backwards compatibility with callers importing TOKEN_RE.
TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,}|[\u4e00-\u9fff]{2,}")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")

# Phase 2 tokenizer spans: CLI flags, dotted/slashed/hyphenated identifiers, or CJK runs.
_BM25_SPAN_RE = re.compile(
    r"--[A-Za-z][A-Za-z0-9_-]{1,}"
    r"|[A-Za-z0-9][A-Za-z0-9_./:-]*[A-Za-z0-9]"
    r"|[A-Za-z]{2,}"
    r"|[\u4e00-\u9fff]{2,}"
)
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")
_SUBPART_SPLIT_RE = re.compile(r"[_./:-]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        # Short English glue words (prevents e.g. libGL.so.1 -> "so" false hits)
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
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
        "being",
        "have",
        "has",
        "had",
        "did",
        "does",
        "not",
        "but",
        "all",
        "any",
        "into",
        "onto",
        "over",
        "under",
        "about",
        "after",
        "before",
        "then",
        "than",
        "just",
        "also",
        "very",
        "some",
        "more",
        "most",
        "only",
        "here",
        "there",
        "their",
        "them",
        "they",
        "your",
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
        "get",
        "got",
        "set",
        "run",
        "see",
        "try",
        "out",
        "off",
        "file",
        "files",
        "code",
        "short",
        "write",
        # Chinese function bigrams
        "一下",
        "一个",
        "这个",
        "那个",
        "什么",
        "怎么",
        "如何",
        "为什么",
        "为何",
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
        "还是",
        "就是",
        "不是",
        "没有",
        "这样",
        "那样",
        "这里",
        "那里",
        "请问",
        "能否",
        "应该",
        "是否",
        "今天",
        "明天",
        "昨天",
        "时候",
        "地方",
        "东西",
        "比较",
        "非常",
        "真的",
        "觉得",
        "关于",
        "一起",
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
    retired: bool = False


@dataclass(frozen=True, slots=True)
class LexicalHit:
    """Ranked match returned by lexical index search, BM25 search, or exact ID lookup."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    score: float
    tag: str
    inline: bool = True
    allow_refresh: bool = False


def is_system_noise(
    text: str,
    *,
    extra_skip_prefixes: Sequence[str] = (),
) -> bool:
    """Return True if text starts with a non-user orchestration/system callback prefix."""
    stripped = text.strip()
    if not stripped:
        return False

    prefixes = (*_BUILTIN_SKIP_PREFIXES, *(p for p in extra_skip_prefixes if p))
    if not prefixes:
        return False
    escaped = "|".join(re.escape(p) for p in prefixes)
    pattern = re.compile(f"{_LEADING_WRAPPER_RE}(?:{escaped})", re.DOTALL)
    return bool(pattern.match(stripped))


def is_trivial_input(
    text: str,
    *,
    extra_skip_prefixes: Sequence[str] = (),
) -> bool:
    """Return True if the prompt should skip knowledge retrieval."""
    stripped = text.strip()
    if not stripped:
        return True

    if is_system_noise(stripped, extra_skip_prefixes=extra_skip_prefixes):
        return True

    cleaned = _TRIVIAL_TRAILING_RE.sub("", stripped).casefold()
    if cleaned in TRIVIAL_EXACT:
        return True

    parts = [p for p in _TRIVIAL_SPLIT_RE.split(cleaned) if p]
    if parts and all(part in TRIVIAL_EXACT for part in parts):
        return True

    if stripped.startswith("/") and len(stripped.split()) == 1:
        return True

    if len(stripped) < 6 and not re.search(r"[/\\._-]", stripped):
        if _CJK_RUN_RE.search(stripped) and tokenize_bm25(stripped):
            return False
        return True

    return False


def _is_valid_ascii_token(token: str) -> bool:
    if len(token) < 2 or token in STOPWORDS:
        return False
    if token.isdigit() and len(token) < 3:
        return False
    return True


def _is_compound_token(token: str) -> bool:
    return any(ch in token for ch in ("_", ".", "/", "-", ":"))


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text into BM25 terms: compound identifiers, camel/delim parts, and CJK 2-grams."""
    if not text:
        return []

    tokens: list[str] = []
    for match in _BM25_SPAN_RE.finditer(text):
        raw = match.group(0)
        if not raw:
            continue

        # CJK contiguous span -> overlapping 2-grams.
        if "\u4e00" <= raw[0] <= "\u9fff":
            run_len = len(raw)
            for idx in range(run_len - 1):
                bigram = raw[idx : idx + 2]
                if bigram not in STOPWORDS:
                    tokens.append(bigram)
            continue

        # ASCII / identifier / path / CLI flag span.
        lower = raw.lower()
        emitted_in_span: set[str] = set()

        if _is_valid_ascii_token(lower):
            tokens.append(lower)
            emitted_in_span.add(lower)

        # Split delimited parts (e.g. libGL.so.1 -> libgl; daemon-reload -> daemon, reload).
        delim_parts = _SUBPART_SPLIT_RE.split(raw.lstrip("-")) if _is_compound_token(raw) else [raw]
        for part in delim_parts:
            if not part:
                continue
            part_lower = part.lower()
            if part_lower not in emitted_in_span and _is_valid_ascii_token(part_lower):
                tokens.append(part_lower)
                emitted_in_span.add(part_lower)

            # Split CamelCase identifiers (e.g. ImportError -> import, error).
            if any(c.isupper() for c in part) and any(c.islower() for c in part):
                for sub in _CAMEL_SPLIT_RE.findall(part):
                    sub_lower = sub.lower()
                    if sub_lower not in emitted_in_span and _is_valid_ascii_token(sub_lower):
                        tokens.append(sub_lower)
                        emitted_in_span.add(sub_lower)

    return tokens


def tokenize(text: str) -> list[str]:
    """Extract deduplicated lowercase search tokens (identifiers, words, and CJK 2-grams)."""
    seen: set[str] = set()
    result: list[str] = []
    for tok in tokenize_bm25(text):
        if tok in seen:
            continue
        seen.add(tok)
        result.append(tok)
    return result


def term_in_text(term: str, haystack_lower: str, ascii_words: set[str]) -> bool:
    """Match a single token with ASCII word-boundary discipline and CJK substring matching."""
    if term.isascii():
        if _is_compound_token(term) and len(term) >= 4:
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
    base_dir = index_path.parent.resolve(strict=False)
    section = ""
    in_retired_section = False
    entries: list[IndexEntry] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            heading = line[3:].strip()
            is_retired_heading = heading.lower().startswith("retired")
            if stop_at_retired and is_retired_heading:
                break
            section = heading
            in_retired_section = is_retired_heading
            continue
        match = INDEX_LINE_RE.match(line)
        if not match:
            continue
        entry_id, rel_target, title, raw_tags = match.groups()
        tags = tuple(
            t.strip().lower() for t in (raw_tags or "").split(",") if t.strip()
        )
        target = (
            (base_dir / rel_target).resolve(strict=False)
            if (".." in rel_target or rel_target.startswith("/"))
            else (base_dir / rel_target)
        )
        entries.append(
            IndexEntry(
                entry_id=entry_id.strip(),
                kind=kind,
                key=f"{key_prefix}:{entry_id.strip()}",
                section=section,
                title=title.strip(),
                tags=tags,
                target=target,
                retired=in_retired_section,
            )
        )
    return entries


def build_doc_bm25_fields(
    *,
    entry_id: str,
    title: str,
    tags: Sequence[str],
    section: str,
    body: str,
) -> tuple[dict[str, float], float, set[str], set[str]]:
    """Compute field-weighted BM25 term frequencies, length, and metadata term sets."""
    tf: dict[str, float] = {}
    meta_terms: set[str] = set()
    tag_terms: set[str] = set()

    for tok in tokenize_bm25(f"{entry_id} {title}"):
        tf[tok] = tf.get(tok, 0.0) + 3.0
        meta_terms.add(tok)

    if tags:
        for tok in tokenize_bm25(" ".join(tags)):
            tf[tok] = tf.get(tok, 0.0) + 2.5
            meta_terms.add(tok)
            tag_terms.add(tok)

    if section:
        for tok in tokenize_bm25(section):
            tf[tok] = tf.get(tok, 0.0) + 1.2

    if body:
        for tok in tokenize_bm25(body):
            tf[tok] = tf.get(tok, 0.0) + 1.0

    doc_len = max(1.0, sum(tf.values()))
    return tf, doc_len, meta_terms, tag_terms


def search_bm25(
    query: str,
    docs: Sequence[_SearchableDoc],
    *,
    project_slug: str | None = None,
    limit: int = 8,
    k1: float = 1.5,
    b: float = 0.75,
    min_score: float = 1.8,
    min_single_term_score: float = 0.8,
    require_min_match: bool = True,
) -> list[LexicalHit]:
    """Rank corpus documents using field-weighted Okapi BM25 over identifiers and CJK 2-grams."""
    if not docs or limit <= 0:
        return []

    bounded_query = (
        f"{query[:3072]}\n{query[-1024:]}"
        if len(query) > _MAX_BM25_QUERY_CHARS
        else query
    )
    raw_q_tokens = tokenize_bm25(bounded_query)
    if not raw_q_tokens:
        return []

    q_terms = list(dict.fromkeys(raw_q_tokens))[:_MAX_BM25_QUERY_TERMS]
    n_docs = len(docs)
    effective_n = max(n_docs, 3)

    doc_tfs: list[dict[str, float]] = []
    doc_lens: list[float] = []
    doc_meta_terms: list[set[str] | frozenset[str]] = []
    doc_tag_terms: list[set[str] | frozenset[str]] = []
    df: Counter[str] = Counter()

    for doc in docs:
        cached_tf = getattr(doc, "tf", None)
        cached_meta = getattr(doc, "meta_terms", None)
        cached_tags = getattr(doc, "tag_terms", None)
        if cached_tf is not None and cached_meta is not None and cached_tags is not None:
            tf = cached_tf
            dl = float(getattr(doc, "doc_len", 0.0)) or max(1.0, sum(tf.values()))
            meta_terms = cached_meta
            tag_terms = cached_tags
        else:
            tf, dl, meta_terms, tag_terms = build_doc_bm25_fields(
                entry_id=doc.entry_id,
                title=doc.title,
                tags=doc.tags,
                section=doc.section,
                body=doc.body,
            )

        for term in q_terms:
            if term in tf:
                df[term] += 1

        doc_tfs.append(tf)
        doc_lens.append(dl)
        doc_meta_terms.append(meta_terms)
        doc_tag_terms.append(tag_terms)

    avgdl = max(1.0, sum(doc_lens) / float(n_docs))
    single_term_query = len(q_terms) == 1

    scored: list[tuple[float, str, _SearchableDoc]] = []
    for idx, doc in enumerate(docs):
        tf = doc_tfs[idx]
        dl = doc_lens[idx]
        meta_terms = doc_meta_terms[idx]
        tag_terms = doc_tag_terms[idx]

        score = 0.0
        matched = 0
        meta_matched = 0
        tag_matched = 0
        compound_matched = 0

        for term in q_terms:
            freq = tf.get(term, 0.0)
            if freq <= 0.0:
                continue
            matched += 1
            if term in meta_terms:
                meta_matched += 1
            if term in tag_terms:
                tag_matched += 1
            if _is_compound_token(term):
                compound_matched += 1

            doc_freq = df[term]
            idf = math.log(1.0 + (effective_n - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        if matched == 0:
            continue

        if single_term_query:
            if score < min_single_term_score:
                continue
            if meta_matched == 0 and score < max(1.4, min_single_term_score):
                continue
        elif require_min_match:
            if tag_matched >= 1 or compound_matched >= 1:
                if score < max(1.1, min_single_term_score):
                    continue
            elif matched < 2 or score < min_score:
                continue
        else:
            if score < min_single_term_score:
                continue
            if matched < 2 and meta_matched < 1 and compound_matched < 1:
                continue

        if project_slug and doc.section and doc.section.casefold() in project_slug.casefold():
            score *= 1.15

        scored.append((round(score, 4), doc.key, doc))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[LexicalHit] = []
    for score, _key, doc in scored[:limit]:
        tag = "local-lesson" if doc.kind == "lesson" else "local-ref"
        results.append(
            LexicalHit(
                entry_id=doc.entry_id,
                kind=doc.kind,
                key=doc.key,
                title=doc.title,
                target=doc.target,
                score=score,
                tag=tag,
                inline=(doc.kind == "lesson"),
                allow_refresh=False,
            )
        )
    return results


@dataclass(frozen=True, slots=True)
class _IndexOnlyDoc:
    entry_id: str
    kind: str
    key: str
    section: str
    title: str
    tags: tuple[str, ...]
    target: Path
    body: str = ""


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
    """Score entries in INDEX.md using lightweight BM25 over identifiers and CJK 2-grams."""
    entries = parse_index_entries(
        index_path,
        kind=kind,
        stop_at_retired=stop_at_retired,
    )
    if not entries:
        return []

    docs = [
        _IndexOnlyDoc(
            entry_id=e.entry_id,
            kind=e.kind,
            key=e.key,
            section=e.section,
            title=e.title,
            tags=e.tags,
            target=e.target,
            body="",
        )
        for e in entries
    ]
    hits = search_bm25(
        query,
        docs,
        project_slug=project_slug,
        limit=limit,
        require_min_match=require_min_match,
    )
    if tag_label is None:
        return hits
    return [
        LexicalHit(
            entry_id=h.entry_id,
            kind=h.kind,
            key=h.key,
            title=h.title,
            target=h.target,
            score=h.score,
            tag=tag_label,
            inline=h.inline,
            allow_refresh=h.allow_refresh,
        )
        for h in hits
    ]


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
