"""Markdown preview formatting, inline snippet extraction, and externalized state readers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
import json
from pathlib import Path
import re
import time

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MD_POINTER_RE = re.compile(
    r"^(?:[-*]\s+)?(?:\*\*)?`?([A-Za-z0-9._/-]+\.md)`?(?:\*\*)?|"
    r"^(?:[-*]\s+)?\[[^\]]+\]\(([^)]+\.md)\)"
)
_SUPERCEDED_RE = re.compile(r"^(?:[-*]\s+)?(?:\*\*)?~~|\bsuperseded\b", re.IGNORECASE)
_EM_DASH_SPLIT_RE = re.compile(r"\s+(?:—|--)\s+|\s*[:：]\s*")

_INLINE_RULES_CACHE: dict[str, object] = {"key": None, "rules": {}}

LESSON_INLINE_MAX_CHARS = 350
REF_INLINE_MAX_CHARS = 450
INLINE_TOTAL_MAX_CHARS = 1100
ACTIVE_STATE_MAX_LINES = 45
RECITE_MAX_LINES = 18
RECITE_SECTION_MAX_LINES = 6


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 of a file, or empty string if unreadable."""
    import hashlib

    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def strip_frontmatter(text: str) -> tuple[str, str]:
    """Return (frontmatter_raw, body) from a Markdown document."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(1), text[match.end() :]


def load_user_profile(path: Path, *, max_chars: int = 2000) -> str:
    """Load user-profile.md stripping HTML comments, blank lines, and # headings."""
    if not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    cleaned = _HTML_COMMENT_RE.sub("", raw)
    lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    joined = "\n".join(lines).strip()
    if not joined:
        return ""
    if len(joined) > max_chars:
        return joined[: max(0, max_chars - 3)].rstrip() + "..."
    return joined


def _extract_valid_header_date(line: str, today: date) -> date | None:
    stripped = line.lstrip("-* \t")
    header = _EM_DASH_SPLIT_RE.split(stripped, maxsplit=1)[0]
    match = _DATE_RE.search(header)
    if not match:
        return None
    try:
        parsed = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None
    if parsed > today:
        return None
    return parsed


def _is_superseded(line: str) -> bool:
    stripped = line.lstrip("-* \t")
    header = _EM_DASH_SPLIT_RE.split(stripped, maxsplit=1)[0]
    return bool(_SUPERCEDED_RE.search(header))


def _is_top_level_md_pointer(line: str) -> bool:
    if line.startswith(("  ", "\t")):
        return False
    stripped = line.strip()
    if not stripped.startswith(("-", "*")):
        return False
    return bool(_MD_POINTER_RE.match(stripped))


def _compact_line(line: str, limit: int) -> str:
    if len(line) <= limit:
        return line
    if limit <= 3:
        return line[:limit]
    return line[: limit - 3].rstrip() + "..."


def _extract_section(text: str, heading: str) -> str:
    lines = text.splitlines()
    target = heading.strip().casefold()
    collecting = False
    collected: list[str] = []
    for line in lines:
        if line.startswith("## "):
            if collecting:
                break
            if line[3:].strip().casefold() == target:
                collecting = True
                collected.append(line)
                continue
        elif collecting:
            collected.append(line)
    return "\n".join(collected).strip()


def format_project_index_preview(
    text: str,
    *,
    max_chars: int = 1200,
    today: date | None = None,
) -> str:
    """Compress a project INDEX.md while preserving Active Snapshot, routing pointers, and newest entries."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    active_snapshot = _extract_section(cleaned, "Active Snapshot")
    if active_snapshot:
        body_lines = [
            line for line in active_snapshot.splitlines()[1:] if line.strip()
        ]
        if body_lines:
            if len(active_snapshot) <= max_chars:
                return active_snapshot
            return _compact_line(active_snapshot, max_chars)

    if len(cleaned) <= max_chars:
        return cleaned

    ref_today = today or date.today()
    pointers: list[tuple[int, str]] = []
    dated: list[tuple[date, int, str]] = []
    others: list[tuple[int, str]] = []
    title_line = ""

    raw_lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    for idx, line in enumerate(raw_lines):
        if idx == 0 and line.startswith("# "):
            title_line = line
            continue
        if line.startswith("#"):
            continue
        if _is_superseded(line):
            continue
        if _is_top_level_md_pointer(line):
            pointers.append((idx, line))
            continue
        parsed_date = _extract_valid_header_date(line, ref_today)
        if parsed_date is not None:
            dated.append((parsed_date, idx, line))
            continue
        others.append((idx, line))

    dated.sort(key=lambda item: (item[0], item[1]), reverse=True)

    footer_template = "[已截断：余 {chars} 字符/{items} 条，勿凭片段推断完整规则，须 read_file 原文]"
    # Reserve worst-case footer space so the final string strictly stays <= max_chars.
    max_footer_len = len(footer_template.format(chars=len(cleaned), items=len(raw_lines))) + 1
    budget = max(0, max_chars - max_footer_len)

    selected: list[str] = []
    used = 0

    def _try_add(line: str, cap: int | None = None) -> bool:
        nonlocal used
        rendered = _compact_line(line, cap) if cap is not None else line
        sep = 1 if selected else 0
        if used + sep + len(rendered) > budget:
            return False
        selected.append(rendered)
        used += sep + len(rendered)
        return True

    if title_line:
        _try_add(title_line, cap=min(120, budget))

    pointer_budget_limit = min(520, budget)
    pointer_used = 0
    kept_pointers = 0
    for _idx, line in pointers:
        compacted = _compact_line(line, 85)
        sep = 1 if selected else 0
        if pointer_used + sep + len(compacted) > pointer_budget_limit:
            break
        if _try_add(compacted):
            pointer_used += sep + len(compacted)
            kept_pointers += 1

    kept_dated = 0
    for _d, _idx, line in dated:
        if _try_add(line, cap=230):
            kept_dated += 1

    kept_others = 0
    for _idx, line in others:
        if _try_add(line, cap=180):
            kept_others += 1

    total_candidates = len(pointers) + len(dated) + len(others)
    kept_total = kept_pointers + kept_dated + kept_others
    omitted_items = max(0, total_candidates - kept_total)
    body = "\n".join(selected)
    omitted_chars = max(0, len(cleaned) - len(body))
    footer = footer_template.format(chars=omitted_chars, items=omitted_items)

    if not body:
        return _compact_line(footer, max_chars)

    combined = f"{body}\n{footer}"
    if len(combined) > max_chars:
        allowed_body = max(0, max_chars - len(footer) - 1)
        body = body[:allowed_body].rstrip()
        combined = f"{body}\n{footer}" if body else _compact_line(footer, max_chars)
    return combined[:max_chars]


def _load_inline_rules(triggers_path: Path) -> dict[str, str]:
    if not triggers_path.is_file():
        return {}
    try:
        st = triggers_path.stat()
    except OSError:
        return {}
    cache_key = (str(triggers_path), st.st_mtime_ns, st.st_size)
    if _INLINE_RULES_CACHE.get("key") == cache_key:
        cached = _INLINE_RULES_CACHE.get("rules")
        if isinstance(cached, dict):
            return cached  # type: ignore[return-value]

    try:
        data = json.loads(triggers_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    raw_rules = data.get("inline_rules") if isinstance(data, dict) else None
    rules: dict[str, str] = {}
    if isinstance(raw_rules, dict):
        for k, v in raw_rules.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                rules[k.strip()] = " ".join(v.split())
    _INLINE_RULES_CACHE["key"] = cache_key
    _INLINE_RULES_CACHE["rules"] = rules
    return rules


_CONTEXT_BOUNDARY_RE = re.compile(
    r"</?kymem_recall_context[^>]*>",
    flags=re.IGNORECASE,
)


def sanitize_inline_snippet(text: str, *, max_chars: int) -> str:
    """Normalize whitespace, strip boundary breakout markers, and cap snippet length."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    while True:
        next_cleaned = _CONTEXT_BOUNDARY_RE.sub("", cleaned)
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    normalized = " ".join(cleaned.split())
    if not normalized:
        return ""
    return _compact_line(normalized, max_chars)


def extract_inline_snippet(
    entry_id: str,
    kind: str,
    target_path: Path,
    *,
    triggers_path: Path | None = None,
    max_chars: int | None = None,
) -> str:
    """Extract a concise inline snippet from triggers inline_rules or target Markdown."""
    limit = max_chars or (LESSON_INLINE_MAX_CHARS if kind == "lesson" else REF_INLINE_MAX_CHARS)

    if triggers_path is not None:
        rules = _load_inline_rules(triggers_path)
        if entry_id in rules:
            return sanitize_inline_snippet(rules[entry_id], max_chars=limit)

    if not target_path.is_file():
        return ""
    try:
        raw = target_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""

    _, body = strip_frontmatter(raw)
    headings = (
        ("Lesson",)
        if kind == "lesson"
        else ("核心机制与结论", "触发场景", "Summary", "Overview", "1.")
    )

    extracted = ""
    lines = body.splitlines()
    for heading in headings:
        collecting = False
        collected: list[str] = []
        for line in lines:
            if line.startswith("## "):
                if collecting:
                    break
                heading_text = line[3:].strip()
                if heading_text.lower().startswith(heading.lower()):
                    collecting = True
                    continue
            elif collecting:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                collected.append(stripped)
        if collected:
            extracted = " ".join(collected)
            break

    if not extracted:
        fallback_lines = [
            line.strip()
            for line in lines
            if line.strip() and not line.lstrip().startswith("#")
        ][:4]
        extracted = " ".join(fallback_lines)

    return sanitize_inline_snippet(extracted, max_chars=limit)


def load_active_state(
    workspace_roots: Sequence[Path],
    *,
    project_slug: str | None,
    active_dir: Path,
    max_age_s: int = 86400,
    now: float | None = None,
) -> tuple[Path | None, str]:
    """Locate and read the freshest non-completed ACTIVE_STATE.md file."""
    candidates: list[Path] = []
    for root in workspace_roots:
        candidates.append(root / ".ai-bridge" / "ACTIVE_STATE.md")
        candidates.append(root / ".ai-context" / "ACTIVE_STATE.md")
    if project_slug:
        candidates.append(active_dir / f"{project_slug}.md")
    candidates.append(active_dir / "default.md")

    current_time = time.time() if now is None else now
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            st = candidate.stat()
        except OSError:
            continue
        if max_age_s > 0 and (current_time - st.st_mtime) > max_age_s:
            continue
        try:
            raw = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        frontmatter, body = strip_frontmatter(raw)
        if re.search(r"^\s*status\s*:\s*completed\s*$", frontmatter, re.IGNORECASE | re.MULTILINE):
            continue
        body_lines = body.strip().splitlines()
        if not body_lines:
            continue
        trimmed = "\n".join(body_lines[:ACTIVE_STATE_MAX_LINES]).strip()
        if trimmed:
            return candidate, trimmed
    return None, ""


def extract_recitation_sections(active_state_body: str) -> str:
    """Extract sections ## 1., ## 5., ## 6. (or fallback first 15 lines) capped at 18 lines."""
    lines = active_state_body.splitlines()
    target_prefixes = ("## 1.", "## 5.", "## 6.")
    selected: list[str] = []
    collecting = False
    section_count = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            if any(stripped.startswith(prefix) for prefix in target_prefixes):
                collecting = True
                section_count = 0
                selected.append(line)
                section_count += 1
            else:
                collecting = False
            continue
        if collecting and stripped:
            if section_count < RECITE_SECTION_MAX_LINES:
                selected.append(line)
                section_count += 1

    if not selected:
        selected = [line for line in lines if line.strip()][:15]

    return "\n".join(selected[:RECITE_MAX_LINES]).strip()
