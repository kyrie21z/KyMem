"""Lifecycle hook handler and unified search engine for KyMem recall."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Any, Literal, TextIO

from kymem.config import KyMemConfig, load_config
from kymem.recall.lexical import (
    is_system_noise,
    is_trivial_input,
    parse_index_entries,
)
from kymem.recall.preview import (
    INLINE_TOTAL_MAX_CHARS,
    compute_file_sha256,
    extract_inline_snippet,
    extract_recitation_sections,
    format_project_index_preview,
    load_active_state,
    load_user_profile,
)
from kymem.recall.state import (
    load_session_state,
    log_hook_event,
    resolve_transcript_path,
    save_session_state,
    scan_transcript_checkpoints,
)

if TYPE_CHECKING:
    from kymem.recall.corpus import CorpusDocument
    from kymem.recall.fusion import FusedCandidate

ClientKind = Literal["antigravity", "codex"]
MAX_RESULTS = 4


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Single recall hit returned by ``RecallEngine.search``."""

    entry_id: str
    kind: str
    key: str
    title: str
    target: str
    score: float
    tag: str
    high_confidence: bool = False
    snippet: str = ""
    channels: tuple[str, ...] = ()
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["channels"] = list(self.channels)
        return data


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Structured response from ``RecallEngine.search``."""

    query: str
    backend: str
    latency_ms: float
    hits: tuple[SearchHit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "backend": self.backend,
            "latency_ms": self.latency_ms,
            "hits": [hit.to_dict() for hit in self.hits],
        }


@dataclass(slots=True)
class _Candidate:
    entry_id: str
    kind: str
    key: str
    title: str
    target: Path
    tag: str
    inline: bool = True
    allow_refresh: bool = False


def detect_client(payload: Mapping[str, Any]) -> ClientKind:
    """Detect whether a hook payload came from Antigravity or Codex."""
    if "hook_event_name" in payload:
        return "codex"
    if "hookEventName" not in payload and (
        "session_id" in payload or "prompt" in payload
    ):
        return "codex"
    return "antigravity"


def format_hook_output(client: ClientKind, event: str, message: str) -> dict[str, Any]:
    """Wrap injected context into the client-specific hook response schema."""
    if not message.strip():
        return {}
    if client == "codex":
        return {
            "hookSpecificOutput": {
                "hookEventName": event,
                "additionalContext": message,
            }
        }
    return {"injectSteps": [{"systemMessage": {"systemMessage": message}}]}


def detect_project(
    workspace_paths: Sequence[str],
    cwd: str,
    project_mappings: Sequence[tuple[str, str]],
) -> str | None:
    """Infer a configured project slug from workspace paths or current working directory."""
    raw_paths = [*workspace_paths, cwd]
    for raw in raw_paths:
        if not raw:
            continue
        norm = str(raw).replace("\\", "/").rstrip("/")
        if not norm:
            continue
        for marker, slug in project_mappings:
            clean_marker = marker.replace("\\", "/").strip("/")
            if not clean_marker:
                continue
            if f"/{clean_marker}/" in f"{norm}/" or norm.endswith(f"/{clean_marker}") or norm == clean_marker:
                return slug
    return None


def _extract_workspace_roots(payload: Mapping[str, Any]) -> list[Path]:
    raw_list: list[str] = []
    for key in ("workspacePaths", "workspace_paths"):
        val = payload.get(key)
        if isinstance(val, list):
            raw_list.extend(str(item) for item in val if isinstance(item, str) and item.strip())
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        raw_list.append(cwd.strip())

    roots: list[Path] = []
    seen: set[str] = set()
    for raw in raw_list:
        if raw in seen:
            continue
        seen.add(raw)
        roots.append(Path(raw))
    return roots


def _extract_conversation_id(payload: Mapping[str, Any]) -> str:
    for key in ("conversationId", "session_id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "default"


def _extract_user_input(payload: Mapping[str, Any]) -> str:
    for key in ("lastUserInput", "prompt"):
        val = payload.get(key)
        if isinstance(val, str):
            return val
    return ""


class RecallEngine:
    """Stateful hybrid recall and lifecycle hook engine driven solely by ``KyMemConfig``."""

    def __init__(self, config: KyMemConfig) -> None:
        self.config = config
        self.recall = config.recall

    def _reserved_state_files(self) -> tuple[str, ...]:
        stats_path = self.recall.lifecycle_stats_path
        if stats_path.parent.resolve(strict=False) == self.recall.state_dir.resolve(strict=False):
            return (stats_path.name,)
        return ()

    def _lookup_index_entry(self, entry_id: str) -> _Candidate | None:
        for index_path, kind, stop_retired in (
            (self.recall.lessons_dir / "INDEX.md", "lesson", True),
            (self.recall.references_dir / "INDEX.md", "ref", False),
        ):
            for entry in parse_index_entries(index_path, kind=kind, stop_at_retired=stop_retired):
                if entry.entry_id == entry_id:
                    return _Candidate(
                        entry_id=entry.entry_id,
                        kind=entry.kind,
                        key=entry.key,
                        title=entry.title,
                        target=entry.target,
                        tag="paired",
                        inline=True,
                        allow_refresh=True,
                    )
        return None

    def _expand_paired_entries(
        self,
        candidates: list[_Candidate],
        *,
        archived_keys: frozenset[str] = frozenset(),
    ) -> list[_Candidate]:
        if not self.recall.paired_entries or not candidates:
            return candidates
        present_ids = {c.entry_id for c in candidates}
        additions: list[_Candidate] = []
        for group in self.recall.paired_entries:
            if any(item_id in present_ids for item_id in group):
                for item_id in group:
                    if item_id not in present_ids:
                        found = self._lookup_index_entry(item_id)
                        if (
                            found is not None
                            and found.key not in archived_keys
                            and found.entry_id not in archived_keys
                        ):
                            present_ids.add(item_id)
                            additions.append(found)
        return candidates + additions

    def _retrieve_hybrid(
        self,
        query: str,
        *,
        project_slug: str | None,
        limit: int,
        lexical_only: bool = False,
        allow_spawn: bool = True,
        require_min_lexical_match: bool = True,
        include_archived: bool = False,
    ) -> tuple[str, list[FusedCandidate]]:
        """Run three-channel recall (signature + vector + BM25 lexical) with RRF and MMR."""
        # Kick off BGE UDS query first so daemon ONNX embedding overlaps local imports + corpus/BM25.
        pending_bge = None
        finish_bge_query = None
        if not lexical_only and self.recall.enabled:
            from kymem.recall.bge_client import finish_bge_query, start_bge_query

            pending_bge = start_bge_query(
                self.config,
                query,
                project_slug=project_slug,
                top_k=max(limit * 2, 6),
            )

        try:
            from kymem.recall.corpus import load_corpus_documents
            from kymem.recall.fusion import ChannelCandidate, fuse_rrf, select_mmr
            from kymem.recall.lexical import search_bm25
            from kymem.recall.lifecycle import (
                build_lifecycle_map,
                load_lifecycle_store,
                parse_frontmatter_lifecycle,
            )
            from kymem.recall.preview import strip_frontmatter
            from kymem.recall.signature import search_signatures

            all_docs = load_corpus_documents(self.recall, include_retired=True)
            lifecycle_records = load_lifecycle_store(self.recall.lifecycle_stats_path)
            lifecycle_map = build_lifecycle_map(
                all_docs,
                lifecycle_records,
                stale_after_days=self.recall.stale_after_days,
            )
            lifecycle_status_by_key: dict[str, str] = {}
            for key, rec in lifecycle_records.items():
                if rec.status == "archived":
                    lifecycle_status_by_key[key] = "archived"
                    lifecycle_status_by_key[rec.entry_id] = "archived"
            for doc in all_docs:
                view = lifecycle_map[doc.key]
                lifecycle_status_by_key[doc.key] = view.status
                lifecycle_status_by_key[doc.entry_id] = view.status

            searchable_docs = (
                all_docs
                if include_archived
                else [
                    doc
                    for doc in all_docs
                    if lifecycle_map[doc.key].status != "archived"
                ]
            )
            docs_by_key: dict[str, CorpusDocument] = {doc.key: doc for doc in searchable_docs}
            docs_by_id: dict[str, CorpusDocument] = {doc.entry_id: doc for doc in searchable_docs}
            pool_limit = max(6, limit * 3)

            # Channel 1: exact knowledge IDs + verbatim error/code/hardware signatures.
            sig_hits = search_signatures(query, searchable_docs, self.recall, limit=pool_limit)
            sig_candidates: list[ChannelCandidate] = []
            for rank, sig in enumerate(sig_hits, start=1):
                if sig.key not in lifecycle_map and sig.target.is_file():
                    try:
                        fm_raw, _ = strip_frontmatter(
                            sig.target.read_text(encoding="utf-8", errors="replace")[:2048]
                        )
                        fm = parse_frontmatter_lifecycle(fm_raw)
                        if fm.status in ("active", "stale", "archived"):
                            lifecycle_status_by_key[sig.key] = fm.status
                            lifecycle_status_by_key[sig.entry_id] = fm.status
                        elif fm.superseded_by:
                            lifecycle_status_by_key[sig.key] = "archived"
                            lifecycle_status_by_key[sig.entry_id] = "archived"
                    except OSError:
                        pass
                doc = docs_by_key.get(sig.key) or docs_by_id.get(sig.entry_id)
                mmr_toks = frozenset(doc.tf.keys()) if (doc is not None and doc.tf is not None) else None
                sig_candidates.append(
                    ChannelCandidate(
                        entry_id=sig.entry_id,
                        kind=sig.kind,
                        key=sig.key,
                        title=sig.title,
                        target=sig.target,
                        channel="signature",
                        rank=rank,
                        raw_score=sig.score,
                        high_confidence=True,
                        exact_id=sig.exact_id,
                        inline=sig.inline,
                        allow_refresh=sig.allow_refresh,
                        text_for_mmr=doc.mmr_text if doc is not None else f"{sig.entry_id} {sig.title}",
                        tag_hint="exact-id" if sig.exact_id else "signature",
                        mmr_tokens=mmr_toks,
                    )
                )

            # Channel 2: lightweight in-memory BM25 (code identifiers + CJK 2-grams).
            lex_hits = search_bm25(
                query,
                searchable_docs,
                project_slug=project_slug,
                limit=pool_limit,
                require_min_match=require_min_lexical_match,
            )
            lex_candidates: list[ChannelCandidate] = []
            for rank, lex in enumerate(lex_hits, start=1):
                doc = docs_by_key.get(lex.key) or docs_by_id.get(lex.entry_id)
                mmr_toks = frozenset(doc.tf.keys()) if (doc is not None and doc.tf is not None) else None
                lex_candidates.append(
                    ChannelCandidate(
                        entry_id=lex.entry_id,
                        kind=lex.kind,
                        key=lex.key,
                        title=lex.title,
                        target=lex.target,
                        channel="lexical",
                        rank=rank,
                        raw_score=lex.score,
                        high_confidence=False,
                        exact_id=False,
                        inline=lex.inline,
                        allow_refresh=False,
                        text_for_mmr=doc.mmr_text if doc is not None else f"{lex.entry_id} {lex.title}",
                        tag_hint=lex.tag,
                        mmr_tokens=mmr_toks,
                    )
                )
        finally:
            bge_resp = (
                finish_bge_query(self.config, pending_bge, allow_spawn=allow_spawn)
                if finish_bge_query is not None
                else None
            )

        vec_candidates: list[ChannelCandidate] = []
        if bge_resp is not None:
            for rank, raw_hit in enumerate(bge_resp.get("hits", []), start=1):
                if not isinstance(raw_hit, dict):
                    continue
                entry_id = str(raw_hit.get("id") or "")
                kind = str(raw_hit.get("kind") or "lesson")
                key = str(raw_hit.get("key") or f"{kind}:{entry_id}")
                title = str(raw_hit.get("title") or entry_id)
                target = Path(str(raw_hit.get("target") or ""))
                score = float(raw_hit.get("score") or 0.0)
                high_conf = bool(raw_hit.get("high_confidence", False))
                doc = docs_by_key.get(key) or docs_by_id.get(entry_id)
                mmr_text = doc.mmr_text if doc is not None else f"{entry_id} {title}"
                mmr_toks = frozenset(doc.tf.keys()) if (doc is not None and doc.tf is not None) else None
                vec_candidates.append(
                    ChannelCandidate(
                        entry_id=entry_id,
                        kind=kind,
                        key=key,
                        title=title,
                        target=target,
                        channel="vector",
                        rank=rank,
                        raw_score=score,
                        high_confidence=high_conf,
                        exact_id=False,
                        inline=True,
                        allow_refresh=high_conf,
                        text_for_mmr=mmr_text,
                        tag_hint=f"bge:{score:.2f}",
                        mmr_tokens=mmr_toks,
                    )
                )

        fused = fuse_rrf(
            {
                "signature": sig_candidates,
                "vector": vec_candidates,
                "lexical": lex_candidates,
            },
            k=self.recall.rrf_k,
            weights={
                "signature": self.recall.rrf_weight_signature,
                "vector": self.recall.rrf_weight_vector,
                "lexical": self.recall.rrf_weight_lexical,
            },
            min_score=self.recall.rrf_min_score,
            vector_solo_min_raw=self.recall.vector_solo_min_score,
            lifecycle_status_by_key=lifecycle_status_by_key,
            stale_decay=self.recall.stale_decay,
            include_archived=include_archived,
        )
        selected = select_mmr(
            fused,
            limit=max(1, limit),
            lambda_param=self.recall.mmr_lambda,
            dup_threshold=self.recall.mmr_dup_threshold,
        )

        if bge_resp is None:
            backend = "lexical"
        elif vec_candidates and (lex_candidates or sig_candidates):
            backend = "hybrid"
        elif vec_candidates:
            backend = "bge"
        elif lex_candidates or sig_candidates:
            backend = "bge+lexical"
        else:
            backend = "bge"

        return backend, selected

    def _snippet_max_chars(self, kind: str, *, remaining: int | None = None) -> int:
        base = max(40, self.recall.max_snippet_chars)
        if kind != "lesson" and base == 350:
            base = 450
        if remaining is None:
            return base
        return min(remaining, base)

    def search(
        self,
        query: str,
        *,
        project_slug: str | None = None,
        top_k: int | None = None,
        lexical_only: bool = False,
        allow_spawn: bool = True,
        apply_skip_filter: bool = False,
        include_archived: bool = False,
        record_telemetry: bool = True,
    ) -> SearchResponse:
        """Run unified three-channel hybrid recall with RRF fusion and MMR deduplication."""
        started = time.perf_counter()
        resolved_top_k = max(1, top_k if top_k is not None else self.recall.top_k)

        if (
            (apply_skip_filter and is_trivial_input(query, extra_skip_prefixes=self.recall.extra_skip_prefixes))
            or is_system_noise(query, extra_skip_prefixes=self.recall.extra_skip_prefixes)
        ):
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return SearchResponse(
                query=query,
                backend="skipped",
                latency_ms=latency_ms,
                hits=(),
            )

        backend, fused_hits = self._retrieve_hybrid(
            query,
            project_slug=project_slug,
            limit=resolved_top_k,
            lexical_only=lexical_only,
            allow_spawn=allow_spawn,
            require_min_lexical_match=True,
            include_archived=include_archived,
        )

        results: list[SearchHit] = []
        for item in fused_hits:
            snippet = extract_inline_snippet(
                item.entry_id,
                item.kind,
                item.target,
                triggers_path=self.recall.triggers_path,
                max_chars=self._snippet_max_chars(item.kind),
            )
            results.append(
                SearchHit(
                    entry_id=item.entry_id,
                    kind=item.kind,
                    key=item.key,
                    title=item.title,
                    target=str(item.target),
                    score=item.rrf_score,
                    tag=item.tag,
                    high_confidence=item.high_confidence,
                    snippet=snippet,
                    channels=item.channels,
                    status=item.lifecycle_status,
                )
            )

        if record_telemetry and results:
            from kymem.recall.lifecycle import record_lifecycle_hits

            record_lifecycle_hits(
                self.recall.lifecycle_stats_path,
                [(hit.key, hit.entry_id, hit.kind) for hit in results],
                stale_after_days=self.recall.stale_after_days,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return SearchResponse(
            query=query,
            backend=backend,
            latency_ms=latency_ms,
            hits=tuple(results),
        )

    def handle_session_start(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Handle SessionStart hook: inject user profile, project INDEX preview, and ACTIVE_STATE."""
        client = detect_client(payload)
        conv_id = _extract_conversation_id(payload)
        roots = _extract_workspace_roots(payload)
        cwd = str(payload.get("cwd") or "")
        workspace_strs = [str(p) for p in roots]
        project_slug = detect_project(workspace_strs, cwd, self.recall.project_mappings)

        state = load_session_state(self.recall.state_dir, conv_id)
        sections: list[str] = []

        profile_text = load_user_profile(self.recall.user_profile_path)
        if profile_text:
            state["profile_hash"] = compute_file_sha256(self.recall.user_profile_path)
            sections.append(
                f"[KB Session Hook] 用户偏好与协作习惯（`{self.recall.user_profile_path}`）：\n"
                f"{profile_text}"
            )

        if project_slug:
            index_path = self.recall.projects_dir / project_slug / "INDEX.md"
            if index_path.is_file():
                try:
                    raw_idx = index_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    raw_idx = ""
                preview = format_project_index_preview(raw_idx)
                if preview:
                    sections.append(
                        f"[KB Project Index] `{project_slug}`（`{index_path}`）：\n{preview}"
                    )

        active_path, active_body = load_active_state(
            roots,
            project_slug=project_slug,
            active_dir=self.recall.context_state_active_dir,
            max_age_s=self.recall.state_max_age_s,
        )
        if active_path is not None and active_body:
            sections.append(
                f"[KB Active State] 外置工作记忆（`{active_path}`）：\n{active_body}"
            )

        transcript_path = resolve_transcript_path(payload, conv_id, self.recall.transcript_roots)
        if transcript_path is not None and transcript_path.is_file():
            offset, ckpts = scan_transcript_checkpoints(transcript_path, 0)
            state["last_transcript_offset"] = offset
            state["last_checkpoint_count"] = ckpts

        save_session_state(
            self.recall.state_dir,
            conv_id,
            state,
            reserved_files=self._reserved_state_files(),
        )
        log_hook_event(
            self.recall.log_path,
            "session_start",
            client=client,
            project=project_slug or "none",
            sections=len(sections),
        )

        if not sections:
            return {}
        return format_hook_output(client, "SessionStart", "\n\n".join(sections))

    def handle_pre_invocation(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Handle PreInvocation (Antigravity) / UserPromptSubmit (Codex) hook."""
        client = detect_client(payload)
        event = str(
            payload.get("hookEventName")
            or payload.get("hook_event_name")
            or ("UserPromptSubmit" if client == "codex" else "PreInvocation")
        )
        conv_id = _extract_conversation_id(payload)
        roots = _extract_workspace_roots(payload)
        cwd = str(payload.get("cwd") or "")
        project_slug = detect_project([str(p) for p in roots], cwd, self.recall.project_mappings)
        user_input = _extract_user_input(payload)

        state = load_session_state(self.recall.state_dir, conv_id)
        initial_num_steps = int(payload.get("initialNumSteps") or 0)
        invocation_num = int(payload.get("invocationNum") or 0)
        prev_num_steps = int(state.get("last_num_steps") or 0)

        compacted = False
        if prev_num_steps > 0 and 0 < initial_num_steps < prev_num_steps:
            compacted = True

        transcript_path = resolve_transcript_path(payload, conv_id, self.recall.transcript_roots)
        new_offset, new_ckpts = scan_transcript_checkpoints(
            transcript_path, int(state.get("last_transcript_offset") or 0)
        )
        state["last_transcript_offset"] = new_offset
        if new_ckpts > 0:
            state["last_checkpoint_count"] = int(state.get("last_checkpoint_count") or 0) + new_ckpts
            compacted = True

        if initial_num_steps > 0:
            state["last_num_steps"] = initial_num_steps

        input_hash = hashlib.sha256(user_input.encode("utf-8", errors="replace")).hexdigest()
        is_new_user_turn = bool(user_input.strip()) and (
            input_hash != state.get("last_input_hash")
        )
        if is_new_user_turn:
            state["turn_count"] = int(state.get("turn_count") or 0) + 1
            if client == "antigravity" and invocation_num > 0:
                # Reset per-turn recitation tracking on a brand-new user message if needed.
                pass

        messages: list[str] = []

        if compacted:
            state["injected_keys"] = {}
            state["refreshed_keys"] = []
            state["last_recited_invocation"] = 0
            active_path, active_body = load_active_state(
                roots,
                project_slug=project_slug,
                active_dir=self.recall.context_state_active_dir,
                max_age_s=self.recall.state_max_age_s,
            )
            if active_path is not None and active_body:
                messages.append(
                    f"[KB Post-Compaction Recovery] 外置工作记忆（`{active_path}`）：\n{active_body}"
                )
            profile_text = load_user_profile(self.recall.user_profile_path)
            if profile_text:
                state["profile_hash"] = compute_file_sha256(self.recall.user_profile_path)
                messages.append(
                    f"[KB Post-Compaction Profile] 用户偏好（`{self.recall.user_profile_path}`）：\n"
                    f"{profile_text}"
                )
            log_hook_event(self.recall.log_path, "post_compaction", client=client, conv=conv_id)
        else:
            current_profile_hash = compute_file_sha256(self.recall.user_profile_path)
            prev_profile_hash = str(state.get("profile_hash") or "")
            if current_profile_hash and prev_profile_hash and current_profile_hash != prev_profile_hash:
                profile_text = load_user_profile(self.recall.user_profile_path)
                if profile_text:
                    state["profile_hash"] = current_profile_hash
                    messages.append(
                        f"[KB Profile Updated] 用户偏好已更新（`{self.recall.user_profile_path}`）：\n"
                        f"{profile_text}"
                    )
                    log_hook_event(self.recall.log_path, "profile_updated", client=client)

        # Recitation pulse: every N invocations (Antigravity) or every N user turns (Codex).
        recite_n = max(1, self.recall.recite_every_n)
        pulse_counter = (
            invocation_num
            if client == "antigravity" and invocation_num > 0
            else int(state.get("turn_count") or 0)
        )
        last_recited = int(state.get("last_recited_invocation") or 0)
        should_recite = (
            not compacted
            and pulse_counter > 0
            and (pulse_counter % recite_n == 0)
            and pulse_counter != last_recited
        )
        if should_recite:
            active_path, active_body = load_active_state(
                roots,
                project_slug=project_slug,
                active_dir=self.recall.context_state_active_dir,
                max_age_s=self.recall.state_max_age_s,
            )
            if active_path is not None and active_body:
                recited = extract_recitation_sections(active_body)
                if recited:
                    state["last_recited_invocation"] = pulse_counter
                    messages.append(
                        f"[KB Recitation Pulse] 目标与约束复述（`{active_path}`）：\n{recited}"
                    )
                    log_hook_event(
                        self.recall.log_path,
                        "recite_pulse",
                        client=client,
                        counter=pulse_counter,
                    )

        # Skip knowledge retrieval for trivial/proxy inputs or repeated tool-loop turns.
        skip_retrieval = is_trivial_input(
            user_input,
            extra_skip_prefixes=self.recall.extra_skip_prefixes,
        ) or (not compacted and not is_new_user_turn and bool(state.get("last_input_hash")))

        if not skip_retrieval:
            state["last_input_hash"] = input_hash
            recall_block = self._retrieve_and_format(
                user_input,
                client=client,
                project_slug=project_slug,
                state=state,
            )
            if recall_block:
                messages.append(recall_block)
        elif is_new_user_turn:
            state["last_input_hash"] = input_hash

        save_session_state(
            self.recall.state_dir,
            conv_id,
            state,
            reserved_files=self._reserved_state_files(),
        )
        if not messages:
            return {}
        return format_hook_output(client, event, "\n\n".join(messages))

    def _retrieve_and_format(
        self,
        user_input: str,
        *,
        client: ClientKind,
        project_slug: str | None,
        state: dict[str, Any],
    ) -> str:
        recall_turn = int(state.get("recall_turn") or 0) + 1
        state["recall_turn"] = recall_turn

        backend, fused_hits = self._retrieve_hybrid(
            user_input,
            project_slug=project_slug,
            limit=max(MAX_RESULTS, self.recall.top_k),
            lexical_only=False,
            allow_spawn=True,
            require_min_lexical_match=True,
        )

        raw_candidates: list[_Candidate] = [
            _Candidate(
                entry_id=item.entry_id,
                kind=item.kind,
                key=item.key,
                title=item.title,
                target=item.target,
                tag=item.tag,
                inline=item.inline,
                allow_refresh=item.allow_refresh,
            )
            for item in fused_hits
        ]

        archived_keys: set[str] = set()
        if self.recall.paired_entries:
            from kymem.recall.corpus import load_corpus_documents
            from kymem.recall.lifecycle import build_lifecycle_map, load_lifecycle_store

            paired_docs = load_corpus_documents(self.recall, include_retired=True)
            paired_records = load_lifecycle_store(self.recall.lifecycle_stats_path)
            paired_map = build_lifecycle_map(
                paired_docs,
                paired_records,
                stale_after_days=self.recall.stale_after_days,
            )
            for doc in paired_docs:
                if paired_map[doc.key].status == "archived":
                    archived_keys.add(doc.key)
                    archived_keys.add(doc.entry_id)

        candidates: list[_Candidate] = []
        seen_keys: set[str] = set()
        seen_ids: set[str] = set()
        for cand in self._expand_paired_entries(
            raw_candidates, archived_keys=frozenset(archived_keys)
        ):
            entry_id = cand.key.split(":", 1)[1] if ":" in cand.key else cand.entry_id
            if cand.key in seen_keys or entry_id in seen_ids:
                continue
            seen_keys.add(cand.key)
            seen_ids.add(entry_id)
            candidates.append(cand)

        # Optional per-project live-state guard (configured via recall.live_state_guards).
        guard_cand: _Candidate | None = None
        if project_slug and project_slug in self.recall.live_state_guards:
            guard_cfg = self.recall.live_state_guards[project_slug]
            guard_cand = _Candidate(
                entry_id="current-state",
                kind="guard",
                key=f"guard:current-state:{project_slug}",
                title=guard_cfg["title"],
                target=Path(guard_cfg["target"]),
                tag="live-state",
                inline=False,
                allow_refresh=False,
            )

        injected_keys: dict[str, int] = state.get("injected_keys", {})
        refreshed_keys: set[str] = set(state.get("refreshed_keys", []))
        refresh_interval = max(1, self.recall.refresh_interval_turns)

        selected: list[_Candidate] = []
        for cand in candidates:
            if cand.key in injected_keys:
                last_turn = int(injected_keys[cand.key])
                can_refresh = (
                    cand.allow_refresh
                    and cand.key not in refreshed_keys
                    and (recall_turn - last_turn) >= refresh_interval
                )
                if not can_refresh:
                    continue
                cand.tag = f"{cand.tag}|refresh"
                refreshed_keys.add(cand.key)
            selected.append(cand)

        if guard_cand is not None and guard_cand.key not in injected_keys:
            if len(selected) >= MAX_RESULTS:
                selected = selected[: MAX_RESULTS - 1] + [guard_cand]
            elif selected:
                selected.append(guard_cand)
        else:
            selected = selected[:MAX_RESULTS]

        if not selected:
            return ""

        header = (
            "[KB Hook] 命中的高置信规范与知识（已内联核心红线，需完整细节时用 `read_file` 核对原文）："
            if client == "codex"
            else "[KB PreInvocation Hook] 命中的高置信规范与知识（已内联核心红线，需完整细节时用 `read_file` 核对原文）："
        )
        lines = ["<kymem_recall_context>", header]
        inline_used = 0
        for cand in selected:
            injected_keys[cand.key] = recall_turn
            lines.append(f"- [{cand.tag}] {cand.entry_id}: {cand.title} -> `{cand.target}`")
            if cand.inline:
                remaining = INLINE_TOTAL_MAX_CHARS - inline_used
                if remaining >= 80:
                    snippet = extract_inline_snippet(
                        cand.entry_id,
                        cand.kind,
                        cand.target,
                        triggers_path=self.recall.triggers_path,
                        max_chars=self._snippet_max_chars(cand.kind, remaining=remaining),
                    )
                    if snippet:
                        lines.append(f"  > {snippet}")
                        inline_used += len(snippet)
        lines.append("</kymem_recall_context>")

        state["injected_keys"] = injected_keys
        state["refreshed_keys"] = sorted(refreshed_keys)
        telemetry_hits = [
            (cand.key, cand.entry_id, cand.kind)
            for cand in selected
            if cand.kind != "guard"
        ]
        if telemetry_hits:
            from kymem.recall.lifecycle import record_lifecycle_hits

            record_lifecycle_hits(
                self.recall.lifecycle_stats_path,
                telemetry_hits,
                stale_after_days=self.recall.stale_after_days,
            )
        log_hook_event(
            self.recall.log_path,
            "pre_invocation",
            client=client,
            project=project_slug or "none",
            hits=len(selected),
            backend=backend,
        )
        return "\n".join(lines)

    def handle_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Dispatch a decoded hook JSON payload to the matching event handler."""
        event = str(payload.get("hookEventName") or payload.get("hook_event_name") or "")
        if event == "SessionStart":
            return self.handle_session_start(payload)
        if event in {"PreInvocation", "UserPromptSubmit"}:
            return self.handle_pre_invocation(payload)
        return {}


def run_hook_stdin(
    config: KyMemConfig | None = None,
    *,
    config_path: Path | str | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Read a hook JSON payload from stdin, run RecallEngine, and write JSON to stdout (fail-open)."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    cfg: KyMemConfig | None = config
    try:
        raw = in_stream.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        if cfg is None:
            cfg = load_config(config_path)
        engine = RecallEngine(cfg)
        result = engine.handle_payload(payload)
        out_stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        out_stream.flush()
    except Exception as exc:  # noqa: BLE001 — hooks must always fail-open
        try:
            if cfg is not None:
                log_hook_event(cfg.recall.log_path, "hook_error", error=str(exc))
        except Exception:  # noqa: BLE001
            pass
        out_stream.write("{}\n")
        out_stream.flush()
    return 0
