"""Reciprocal Rank Fusion (RRF) and Maximal Marginal Relevance (MMR) deduplication."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path

DEFAULT_RRF_K = 60
DEFAULT_RRF_WEIGHTS: Mapping[str, float] = {
    "signature": 1.6,
    "vector": 1.0,
    "lexical": 0.85,
}
DEFAULT_RRF_MIN_SCORE = 0.012
DEFAULT_VECTOR_SOLO_MIN_SCORE = 0.60
DEFAULT_MMR_LAMBDA = 0.7
DEFAULT_MMR_DUP_THRESHOLD = 0.85


@dataclass(frozen=True, slots=True)
class ChannelCandidate:
    """Single ranked hit from one recall channel (signature, vector, or lexical)."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    channel: str
    rank: int
    raw_score: float
    high_confidence: bool = False
    exact_id: bool = False
    inline: bool = True
    allow_refresh: bool = False
    text_for_mmr: str = ""
    tag_hint: str = ""
    mmr_tokens: frozenset[str] | None = None


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """Unified candidate after multi-channel RRF fusion."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    rrf_score: float
    channels: tuple[str, ...]
    channel_scores: dict[str, float] = field(default_factory=dict)
    high_confidence: bool = False
    exact_id: bool = False
    tag: str = ""
    inline: bool = True
    allow_refresh: bool = False
    text_for_mmr: str = ""
    mmr_tokens: frozenset[str] | None = None
    lifecycle_status: str = "active"


def _build_fused_tag(
    *,
    kind: str,
    exact_id: bool,
    channels: tuple[str, ...],
    channel_scores: Mapping[str, float],
    tag_hint: str,
) -> str:
    if exact_id or tag_hint == "exact-id":
        return "exact-id"
    if "signature" in channels:
        if "vector" in channels:
            return f"sig+bge:{channel_scores['vector']:.2f}"
        if "lexical" in channels:
            return "sig+lex"
        return "signature"
    if "vector" in channels:
        return f"bge:{channel_scores['vector']:.2f}"
    if tag_hint:
        return tag_hint
    return "local-lesson" if kind == "lesson" else "local-ref"


def fuse_rrf(
    candidates_by_channel: Mapping[str, Sequence[ChannelCandidate]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
    min_score: float = DEFAULT_RRF_MIN_SCORE,
    vector_solo_min_raw: float = DEFAULT_VECTOR_SOLO_MIN_SCORE,
    lifecycle_status_by_key: Mapping[str, str] | None = None,
    stale_decay: float = 0.65,
    include_archived: bool = False,
) -> list[FusedCandidate]:
    """Fuse ranked lists from multiple recall channels via weighted Reciprocal Rank Fusion."""
    effective_k = max(1, int(k))
    resolved_weights = dict(DEFAULT_RRF_WEIGHTS)
    if weights:
        resolved_weights.update(weights)

    channel_order = ("signature", "vector", "lexical")
    ordered_names = list(channel_order) + [
        name for name in candidates_by_channel if name not in channel_order
    ]

    acc: dict[str, dict[str, object]] = {}
    id_to_canonical_key: dict[str, str] = {}

    for channel_name in ordered_names:
        items = candidates_by_channel.get(channel_name, ())
        weight = float(resolved_weights.get(channel_name, 1.0))
        if weight <= 0.0:
            continue

        seen_in_channel: set[str] = set()
        for idx, cand in enumerate(items, start=1):
            rank = cand.rank if cand.rank >= 1 else idx
            canonical_key = id_to_canonical_key.get(cand.entry_id, cand.key)
            if canonical_key in seen_in_channel:
                continue
            seen_in_channel.add(canonical_key)
            id_to_canonical_key.setdefault(cand.entry_id, canonical_key)

            contribution = weight / float(effective_k + rank)
            slot = acc.get(canonical_key)
            if slot is None:
                acc[canonical_key] = {
                    "entry_id": cand.entry_id,
                    "kind": cand.kind,
                    "key": canonical_key,
                    "title": cand.title,
                    "target": cand.target,
                    "rrf_score": contribution,
                    "channels": [channel_name],
                    "channel_scores": {channel_name: cand.raw_score},
                    "high_confidence": cand.high_confidence,
                    "exact_id": cand.exact_id,
                    "inline": cand.inline,
                    "allow_refresh": cand.allow_refresh,
                    "text_for_mmr": cand.text_for_mmr or cand.title,
                    "mmr_tokens": cand.mmr_tokens,
                    "tag_hint": cand.tag_hint,
                }
            else:
                slot["rrf_score"] = float(slot["rrf_score"]) + contribution
                channels_list = slot["channels"]
                assert isinstance(channels_list, list)
                channels_list.append(channel_name)
                score_map = slot["channel_scores"]
                assert isinstance(score_map, dict)
                score_map[channel_name] = cand.raw_score
                slot["high_confidence"] = bool(slot["high_confidence"]) or cand.high_confidence
                slot["exact_id"] = bool(slot["exact_id"]) or cand.exact_id
                slot["inline"] = bool(slot["inline"]) or cand.inline
                slot["allow_refresh"] = bool(slot["allow_refresh"]) or cand.allow_refresh
                if len(cand.text_for_mmr) > len(str(slot["text_for_mmr"])):
                    slot["text_for_mmr"] = cand.text_for_mmr
                if slot["mmr_tokens"] is None and cand.mmr_tokens is not None:
                    slot["mmr_tokens"] = cand.mmr_tokens
                if not slot["tag_hint"] and cand.tag_hint:
                    slot["tag_hint"] = cand.tag_hint

    clamped_decay = min(1.0, max(0.01, float(stale_decay)))
    status_lookup = lifecycle_status_by_key or {}

    fused: list[FusedCandidate] = []
    for slot in acc.values():
        key = str(slot["key"])
        entry_id = str(slot["entry_id"])
        lifecycle_status = status_lookup.get(key) or status_lookup.get(entry_id) or "active"
        if lifecycle_status == "archived" and not include_archived:
            continue

        raw_rrf = float(slot["rrf_score"])
        exact_id = bool(slot["exact_id"])
        pre_decay_score = round(raw_rrf, 6)
        if not exact_id and pre_decay_score < min_score:
            continue

        if lifecycle_status in ("stale", "archived"):
            raw_rrf *= clamped_decay

        score = round(raw_rrf, 6)
        channels_tuple = tuple(slot["channels"])  # type: ignore[arg-type]

        channel_scores = dict(slot["channel_scores"])  # type: ignore[arg-type]
        if (
            not exact_id
            and channels_tuple == ("vector",)
            and float(channel_scores.get("vector", 0.0)) < vector_solo_min_raw
        ):
            continue

        high_conf = (
            bool(slot["high_confidence"])
            or exact_id
            or ("signature" in channels_tuple)
            or (len(channels_tuple) >= 2)
        )
        tag = _build_fused_tag(
            kind=str(slot["kind"]),
            exact_id=exact_id,
            channels=channels_tuple,
            channel_scores=channel_scores,
            tag_hint=str(slot["tag_hint"]),
        )
        if lifecycle_status == "stale":
            tag = f"{tag}|stale"
        elif lifecycle_status == "archived":
            tag = f"{tag}|archived"

        fused.append(
            FusedCandidate(
                entry_id=entry_id,
                kind=str(slot["kind"]),
                key=key,
                title=str(slot["title"]),
                target=slot["target"],  # type: ignore[arg-type]
                rrf_score=score,
                channels=channels_tuple,
                channel_scores=channel_scores,
                high_confidence=high_conf,
                exact_id=exact_id,
                tag=tag,
                inline=bool(slot["inline"]),
                allow_refresh=bool(slot["allow_refresh"]),
                text_for_mmr=str(slot["text_for_mmr"]),
                mmr_tokens=slot["mmr_tokens"],  # type: ignore[arg-type]
                lifecycle_status=lifecycle_status,
            )
        )

    fused.sort(
        key=lambda item: (
            0 if item.exact_id else 1,
            -item.rrf_score,
            item.key,
        )
    )
    return fused


def _token_cosine_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Ochiai / binary cosine similarity between two token sets in [0, 1]."""
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap == 0:
        return 0.0
    return overlap / math.sqrt(len(a) * len(b))


def select_mmr(
    candidates: Sequence[FusedCandidate],
    *,
    limit: int = 4,
    lambda_param: float = DEFAULT_MMR_LAMBDA,
    dup_threshold: float = DEFAULT_MMR_DUP_THRESHOLD,
    tokenize_fn: Callable[[str], Sequence[str]] | None = None,
) -> list[FusedCandidate]:
    """Select diverse top-k candidates using Maximal Marginal Relevance (MMR)."""
    if limit <= 0 or not candidates:
        return []

    lam = min(1.0, max(0.0, float(lambda_param)))
    if tokenize_fn is None:
        from kymem.recall.lexical import tokenize_bm25

        tokenize_fn = tokenize_bm25

    pinned = [c for c in candidates if c.exact_id]
    pool = [c for c in candidates if not c.exact_id]

    selected: list[FusedCandidate] = list(pinned[:limit])
    if len(selected) >= limit or not pool:
        return selected[:limit]

    max_rrf = max((c.rrf_score for c in pool), default=1.0)
    if max_rrf <= 0.0:
        max_rrf = 1.0

    token_sets: dict[str, frozenset[str]] = {
        c.key: (
            c.mmr_tokens
            if c.mmr_tokens is not None
            else frozenset(tokenize_fn(c.text_for_mmr or c.title))
        )
        for c in (*selected, *pool)
    }

    remaining = list(pool)
    while remaining and len(selected) < limit:
        if not selected:
            # Always keep the top-ranked candidate first.
            selected.append(remaining.pop(0))
            continue

        best_idx = -1
        best_mmr = -math.inf
        for idx, cand in enumerate(remaining):
            cand_tokens = token_sets[cand.key]
            max_sim = max(
                _token_cosine_similarity(cand_tokens, token_sets[chosen.key])
                for chosen in selected
            )
            if (
                dup_threshold < 1.0
                and max_sim >= dup_threshold
                and "signature" not in cand.channels
            ):
                continue

            rel = cand.rrf_score / max_rrf
            mmr_score = lam * rel - (1.0 - lam) * max_sim
            if mmr_score > best_mmr + 1e-12:
                best_mmr = mmr_score
                best_idx = idx

        if best_idx < 0:
            break
        selected.append(remaining.pop(best_idx))

    return selected
