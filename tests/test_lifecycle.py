"""Unit and integration tests for Lesson lifecycle telemetry, staleness decay, and CLI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from kymem.cli import main as cli_main
from kymem.config import ConfigError, load_config
from kymem.recall.corpus import CorpusDocument, load_corpus_documents
from kymem.recall.fusion import ChannelCandidate, fuse_rrf
from kymem.recall.hook import RecallEngine
from kymem.recall.lifecycle import (
    LifecycleRecord,
    collect_archive_candidates,
    collect_lifecycle_stats,
    load_lifecycle_store,
    parse_frontmatter_lifecycle,
    record_lifecycle_hits,
    resolve_entry_lifecycle,
)
from kymem.recall.state import MAX_STATE_FILES, save_session_state


def _write_lifecycle_workspace(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "workspace"
    lessons = ws / "lessons"
    refs = ws / "references"
    lessons.mkdir(parents=True)
    refs.mkdir(parents=True)

    (lessons / "INDEX.md").write_text(
        "\n".join(
            [
                "# Lessons Index",
                "",
                "## Runtime",
                "- [L-20260101-active](L-20260101-active.md) — Active proxy gateway configuration `[proxy, gateway, curl]`",
                "- [L-20260102-stale](L-20260102-stale.md) — Stale proxy gateway configuration `[proxy, gateway, curl]`",
                "- [L-20260103-archived](L-20260103-archived.md) — Archived frontmatter gateway note `[proxy, gateway, archived]`",
                "- [L-20260104-superseded](L-20260104-superseded.md) — Superseded gateway note `[proxy, gateway, legacy]`",
                "- [L-20260105-unused](L-20260105-unused.md) — Long unused auto-stale note `[docker, container, storage]`",
                "",
                "## Retired",
                "- [L-20260106-retired](L-20260106-retired.md) — Retired section gateway note `[proxy, gateway, retired]`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (refs / "INDEX.md").write_text(
        "# References\n\n## Cards\n- [C-ref-card](C-ref-card.md) — Active reference card `[reference]`\n",
        encoding="utf-8",
    )

    (lessons / "L-20260101-active.md").write_text(
        "---\nstatus: active\nupdated_at: 2026-12-30\n---\n# L-20260101-active\nUse proxy gateway port 10820 for bulk downloads.\n",
        encoding="utf-8",
    )
    (lessons / "L-20260102-stale.md").write_text(
        "---\nstatus: stale\ndeprecated_reason: older proxy config\n---\n# L-20260102-stale\nUse proxy gateway port 10820 for bulk downloads.\n",
        encoding="utf-8",
    )
    (lessons / "L-20260103-archived.md").write_text(
        "---\nstatus: archived\ndeprecated_reason: replaced by newer gateway\n---\n# L-20260103-archived\nArchived proxy gateway guidance.\n",
        encoding="utf-8",
    )
    (lessons / "L-20260104-superseded.md").write_text(
        "---\nsuperseded_by: L-20260101-active\n---\n# L-20260104-superseded\nSuperseded proxy gateway guidance.\n",
        encoding="utf-8",
    )
    l5_path = lessons / "L-20260105-unused.md"
    l5_path.write_text(
        "# L-20260105-unused\nCheck docker container storage overlay2 quota when disk fills.\n",
        encoding="utf-8",
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).timestamp()
    os.utime(l5_path, (old_ts, old_ts))

    (lessons / "L-20260106-retired.md").write_text(
        "# L-20260106-retired\nRetired proxy gateway checklist.\n",
        encoding="utf-8",
    )
    (refs / "C-ref-card.md").write_text(
        "# C-ref-card\nActive reference details.\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "kymem.toml"
    cfg_path.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "home").as_posix()}"',
                f'workspace = "{ws.as_posix()}"',
                "",
                "[recall]",
                "enabled = false",
                f'state_dir = "{(tmp_path / "state").as_posix()}"',
                "stale_after_days = 45",
                "stale_decay = 0.65",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return ws, cfg_path


def test_parse_frontmatter_lifecycle_variants() -> None:
    fm = parse_frontmatter_lifecycle(
        """
status: "archived" # inline comment
superseded_by: 'L-010'
deprecated_reason: replaced by new workflow
updated_at: 2026-10-01
"""
    )
    assert fm.status == "archived"
    assert fm.superseded_by == "L-010"
    assert fm.deprecated_reason == "replaced by new workflow"
    assert fm.updated_at == "2026-10-01"

    retired_fm = parse_frontmatter_lifecycle("status: retired\ndate: 2025-01-15\n")
    assert retired_fm.status == "archived"
    assert retired_fm.updated_at == "2025-01-15"


def test_frontmatter_authority_overrides_telemetry() -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    old_epoch = (now - timedelta(days=120)).timestamp()

    # Frontmatter status: active overrides 120 unused days.
    active_doc = CorpusDocument(
        entry_id="L-100",
        kind="lesson",
        key="lesson:L-100",
        section="Core",
        title="Pinned active lesson",
        tags=(),
        target=Path("/tmp/L-100.md"),
        fm_status="active",
        mtime_epoch=old_epoch,
    )
    view_active = resolve_entry_lifecycle(active_doc, None, stale_after_days=30, now=now)
    assert view_active.status == "active"
    assert view_active.status_source == "frontmatter"
    assert view_active.consecutive_unused_days == 120

    # Frontmatter status: archived overrides recent hit telemetry.
    archived_doc = CorpusDocument(
        entry_id="L-101",
        kind="lesson",
        key="lesson:L-101",
        section="Core",
        title="Archived lesson",
        tags=(),
        target=Path("/tmp/L-101.md"),
        fm_status="archived",
        deprecated_reason="obsolete",
    )
    recent_rec = LifecycleRecord(
        key="lesson:L-101",
        entry_id="L-101",
        kind="lesson",
        hits=15,
        first_seen_at="2026-12-01T00:00:00Z",
        last_hit_at="2026-12-31T11:00:00Z",
        consecutive_unused_days=0,
        status="active",
    )
    view_arch = resolve_entry_lifecycle(archived_doc, recent_rec, stale_after_days=30, now=now)
    assert view_arch.status == "archived"
    assert view_arch.status_source == "frontmatter"
    assert view_arch.hits == 15

    # superseded_by without explicit status maps to archived.
    sup_doc = CorpusDocument(
        entry_id="L-102",
        kind="lesson",
        key="lesson:L-102",
        section="Core",
        title="Superseded",
        tags=(),
        target=Path("/tmp/L-102.md"),
        superseded_by="L-200",
    )
    view_sup = resolve_entry_lifecycle(sup_doc, None, stale_after_days=30, now=now)
    assert view_sup.status == "archived"
    assert "L-200" in view_sup.deprecated_reason


def test_record_lifecycle_hits_atomic_and_auto_recovery(tmp_path: Path) -> None:
    store_path = tmp_path / "state" / "lifecycle_stats.json"
    t0 = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=60)
    t2 = t1 + timedelta(days=1)

    assert record_lifecycle_hits(
        store_path,
        [("lesson:L-001", "L-001", "lesson"), ("lesson:L-002", "L-002", "lesson")],
        now=t0,
        stale_after_days=45,
    )
    data = load_lifecycle_store(store_path)
    assert data["lesson:L-001"].hits == 1
    assert data["lesson:L-002"].hits == 1

    # Hit only L-001 after 60 days -> L-002 becomes stale with 60 unused days.
    assert record_lifecycle_hits(
        store_path,
        [("lesson:L-001", "L-001", "lesson")],
        now=t1,
        stale_after_days=45,
    )
    data = load_lifecycle_store(store_path)
    assert data["lesson:L-001"].hits == 2
    assert data["lesson:L-001"].consecutive_unused_days == 0
    assert data["lesson:L-001"].status == "active"
    assert data["lesson:L-002"].consecutive_unused_days == 60
    assert data["lesson:L-002"].status == "stale"

    # Re-hitting L-002 revives it from auto-stale back to active.
    assert record_lifecycle_hits(
        store_path,
        [("lesson:L-002", "L-002", "lesson")],
        now=t2,
        stale_after_days=45,
    )
    data = load_lifecycle_store(store_path)
    assert data["lesson:L-002"].hits == 2
    assert data["lesson:L-002"].consecutive_unused_days == 0
    assert data["lesson:L-002"].status == "active"


def test_corrupt_lifecycle_store_recovers_gracefully(tmp_path: Path) -> None:
    store_path = tmp_path / "lifecycle_stats.json"
    store_path.write_text("{corrupt json", encoding="utf-8")
    assert load_lifecycle_store(store_path) == {}
    assert record_lifecycle_hits(store_path, [("lesson:L-001", "L-001", "lesson")])
    reloaded = load_lifecycle_store(store_path)
    assert reloaded["lesson:L-001"].hits == 1


def test_fuse_rrf_applies_stale_decay_and_filters_archived() -> None:
    c_active = ChannelCandidate(
        entry_id="L-001",
        kind="lesson",
        key="lesson:L-001",
        title="Active",
        target=Path("/tmp/L-001.md"),
        channel="lexical",
        rank=2,
        raw_score=2.0,
    )
    c_stale = ChannelCandidate(
        entry_id="L-002",
        kind="lesson",
        key="lesson:L-002",
        title="Stale",
        target=Path("/tmp/L-002.md"),
        channel="lexical",
        rank=1,
        raw_score=3.0,
    )
    c_archived = ChannelCandidate(
        entry_id="L-003",
        kind="lesson",
        key="lesson:L-003",
        title="Archived",
        target=Path("/tmp/L-003.md"),
        channel="vector",
        rank=1,
        raw_score=0.95,
        high_confidence=True,
    )

    statuses = {
        "lesson:L-001": "active",
        "lesson:L-002": "stale",
        "lesson:L-003": "archived",
    }

    fused_default = fuse_rrf(
        {"lexical": [c_stale, c_active], "vector": [c_archived]},
        min_score=0.001,
        lifecycle_status_by_key=statuses,
        stale_decay=0.65,
        include_archived=False,
    )
    ids = [item.entry_id for item in fused_default]
    assert "L-003" not in ids
    # Active rank-2 beats stale rank-1 once 0.65 decay is applied.
    assert ids == ["L-001", "L-002"]
    assert fused_default[1].lifecycle_status == "stale"
    assert "|stale" in fused_default[1].tag

    fused_with_archived = fuse_rrf(
        {"lexical": [c_stale, c_active], "vector": [c_archived]},
        min_score=0.001,
        lifecycle_status_by_key=statuses,
        stale_decay=0.65,
        include_archived=True,
    )
    arch_hits = [item for item in fused_with_archived if item.entry_id == "L-003"]
    assert len(arch_hits) == 1
    assert arch_hits[0].lifecycle_status == "archived"
    assert "|archived" in arch_hits[0].tag


def test_engine_search_decay_archive_filter_and_telemetry(tmp_path: Path) -> None:
    ws, cfg_path = _write_lifecycle_workspace(tmp_path)
    cfg = load_config(cfg_path)
    engine = RecallEngine(cfg)

    # Default search excludes archived (frontmatter, superseded, retired)
    # and ranks active ahead of stale.
    resp = engine.search("proxy gateway port 10820", top_k=5, lexical_only=True)
    hit_ids = [h.entry_id for h in resp.hits]
    assert "L-20260101-active" in hit_ids
    assert "L-20260102-stale" in hit_ids
    assert "L-20260103-archived" not in hit_ids
    assert "L-20260104-superseded" not in hit_ids
    assert "L-20260106-retired" not in hit_ids
    assert hit_ids.index("L-20260101-active") < hit_ids.index("L-20260102-stale")

    # Even exact ID lookup blocks archived entries unless --include-archived is passed.
    exact_blocked = engine.search("L-20260103-archived L-20260106-retired", top_k=5, lexical_only=True)
    assert exact_blocked.hits == ()

    exact_allowed = engine.search(
        "L-20260103-archived L-20260106-retired",
        top_k=5,
        lexical_only=True,
        include_archived=True,
    )
    allowed_ids = {h.entry_id for h in exact_allowed.hits}
    assert {"L-20260103-archived", "L-20260106-retired"}.issubset(allowed_ids)
    assert all(
        h.status == "archived"
        for h in exact_allowed.hits
        if h.entry_id in {"L-20260103-archived", "L-20260106-retired"}
    )

    # Telemetry file recorded hits without touching original Markdown files.
    store = load_lifecycle_store(cfg.recall.lifecycle_stats_path)
    assert store["lesson:L-20260101-active"].hits >= 1
    assert "status: archived" in (ws / "lessons" / "L-20260103-archived.md").read_text(encoding="utf-8")


def test_bge_vector_archived_entry_is_filtered_by_default(tmp_path: Path) -> None:
    _ws, cfg_path = _write_lifecycle_workspace(tmp_path)
    cfg = load_config(cfg_path, env={"KYMEM_RECALL_ENABLED": "1"})
    engine = RecallEngine(cfg)

    fake_bge = {
        "hits": [
            {
                "id": "L-20260103-archived",
                "kind": "lesson",
                "key": "lesson:L-20260103-archived",
                "title": "Archived frontmatter gateway note",
                "target": str(cfg.recall.lessons_dir / "L-20260103-archived.md"),
                "score": 0.95,
                "high_confidence": True,
            },
            {
                "id": "L-20260101-active",
                "kind": "lesson",
                "key": "lesson:L-20260101-active",
                "title": "Active proxy gateway configuration",
                "target": str(cfg.recall.lessons_dir / "L-20260101-active.md"),
                "score": 0.85,
                "high_confidence": True,
            },
        ]
    }
    with (
        patch("kymem.recall.bge_client.start_bge_query", return_value="pending"),
        patch("kymem.recall.bge_client.finish_bge_query", return_value=fake_bge),
    ):
        resp = engine.search("proxy gateway", top_k=4, lexical_only=False, allow_spawn=False)
        hit_ids = [h.entry_id for h in resp.hits]
        assert "L-20260103-archived" not in hit_ids
        assert hit_ids[0] == "L-20260101-active"
        assert "L-20260102-stale" in hit_ids


def test_pre_invocation_records_lifecycle_telemetry(tmp_path: Path) -> None:
    _ws, cfg_path = _write_lifecycle_workspace(tmp_path)
    cfg = load_config(cfg_path)
    engine = RecallEngine(cfg)

    payload = {
        "event": "PreInvocation",
        "conversationId": "conv-life-1",
        "lastUserInput": "Check proxy gateway port 10820 for curl downloads",
    }
    out = engine.handle_pre_invocation(payload)
    assert out  # injected context
    store = load_lifecycle_store(cfg.recall.lifecycle_stats_path)
    assert store["lesson:L-20260101-active"].hits == 1


def test_cli_stats_and_archive_candidates_are_read_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, cfg_path = _write_lifecycle_workspace(tmp_path)
    before_mtimes = {
        p: (p.stat().st_mtime_ns, p.read_text(encoding="utf-8"))
        for p in sorted(ws.rglob("*.md"))
    }

    # Record a hit on active lesson via search CLI first.
    rc = cli_main(["--config", str(cfg_path), "search", "--lexical-only", "proxy gateway 10820", "--json"])
    assert rc == 0
    search_data = json.loads(capsys.readouterr().out)
    assert any(h["entry_id"] == "L-20260101-active" for h in search_data["hits"])

    # kymem stats --json
    rc = cli_main(["--config", str(cfg_path), "stats", "--stale-days", "45", "--json"])
    assert rc == 0
    stats_data = json.loads(capsys.readouterr().out)
    assert stats_data["total"] == 7
    assert stats_data["counts"]["archived"] == 3  # archived, superseded, retired
    assert stats_data["counts"]["stale"] == 2     # frontmatter stale, auto-stale 90d
    assert stats_data["counts"]["active"] == 2    # active lesson, C-ref-card
    assert any(item["entry_id"] == "L-20260101-active" and item["hits"] >= 1 for item in stats_data["hottest"])
    stale_ids = {item["entry_id"] for item in stats_data["stale_entries"]}
    assert stale_ids == {"L-20260102-stale", "L-20260105-unused"}

    # kymem archive-candidates --format markdown
    rc = cli_main(["--config", str(cfg_path), "archive-candidates", "--format", "markdown"])
    assert rc == 0
    md_out = capsys.readouterr().out
    assert "# KyMem Archive Candidates" in md_out
    assert "- [ ] **L-20260105-unused**" in md_out
    assert "- [ ] **L-20260102-stale**" in md_out
    assert "L-20260101-active" not in md_out

    # kymem archive-candidates --format json
    rc = cli_main(["--config", str(cfg_path), "archive-candidates", "--format", "json"])
    assert rc == 0
    ac_data = json.loads(capsys.readouterr().out)
    assert ac_data["count"] == 2
    assert {c["entry_id"] for c in ac_data["candidates"]} == {"L-20260102-stale", "L-20260105-unused"}

    # Verify zero mutations to original Markdown files.
    for path, (mtime_ns, content) in before_mtimes.items():
        assert path.stat().st_mtime_ns == mtime_ns
        assert path.read_text(encoding="utf-8") == content


def test_config_validates_stale_decay_bounds(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("[recall]\nstale_decay = 0.0\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_cfg)

    bad_cfg2 = tmp_path / "bad2.toml"
    bad_cfg2.write_text("[recall]\nstale_decay = 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_cfg2)


def test_session_pruning_preserves_lifecycle_store_and_corpus_cache(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    lifecycle_file = state_dir / "lifecycle_stats.json"
    corpus_cache = state_dir / "hybrid_corpus_cache.json"
    lifecycle_file.write_text('{"version": 1, "entries": {}}', encoding="utf-8")
    corpus_cache.write_text('{"version": 5, "entries": {}}', encoding="utf-8")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=365)).timestamp()
    os.utime(lifecycle_file, (old_ts, old_ts))
    os.utime(corpus_cache, (old_ts, old_ts))

    for idx in range(MAX_STATE_FILES + 5):
        (state_dir / f"sess_{idx:03d}.json").write_text("{}", encoding="utf-8")

    save_session_state(state_dir, "sess_latest", {"recall_turn": 1})
    assert lifecycle_file.is_file()
    assert corpus_cache.is_file()


def test_default_min_score_preserves_single_channel_stale_and_include_archived_keyword(
    tmp_path: Path,
) -> None:
    _ws, cfg_path = _write_lifecycle_workspace(tmp_path)
    cfg = load_config(cfg_path)
    engine = RecallEngine(cfg)

    # Single-channel BM25 on auto-stale L-20260105-unused must survive default min_score=0.012
    # and carry the stale status + decayed score.
    stale_resp = engine.search("docker container storage quota", top_k=5, lexical_only=True)
    assert [h.entry_id for h in stale_resp.hits] == ["L-20260105-unused"]
    assert stale_resp.hits[0].status == "stale"
    assert "|stale" in stale_resp.hits[0].tag

    # Keyword search with include_archived=True must return archived/retired entries too.
    arch_resp = engine.search(
        "Retired proxy gateway checklist",
        top_k=5,
        lexical_only=True,
        include_archived=True,
    )
    arch_ids = [h.entry_id for h in arch_resp.hits]
    assert "L-20260106-retired" in arch_ids
    retired_hit = next(h for h in arch_resp.hits if h.entry_id == "L-20260106-retired")
    assert retired_hit.status == "archived"
    assert "|archived" in retired_hit.tag


def test_frontmatter_updated_at_and_unindexed_exact_id_override_telemetry(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    refreshed_doc = CorpusDocument(
        entry_id="L-20260110-refreshed",
        kind="lesson",
        key="lesson:L-20260110-refreshed",
        section="Core",
        title="Freshly edited doc",
        tags=(),
        target=tmp_path / "L-20260110-refreshed.md",
        fm_updated_at="2026-12-30",
    )
    old_hit = LifecycleRecord(
        key="lesson:L-20260110-refreshed",
        entry_id="L-20260110-refreshed",
        kind="lesson",
        hits=1,
        first_seen_at="2026-09-01T00:00:00Z",
        last_hit_at="2026-09-01T00:00:00Z",
        consecutive_unused_days=121,
        status="stale",
    )
    view = resolve_entry_lifecycle(refreshed_doc, old_hit, stale_after_days=45, now=now)
    assert view.status == "active"
    assert view.consecutive_unused_days == 1

    # Unindexed exact-ID file with frontmatter status: active overrides telemetry archived.
    ws, cfg_path = _write_lifecycle_workspace(tmp_path)
    unindexed = ws / "lessons" / "L-20260201-unindexed.md"
    unindexed.write_text(
        "---\nstatus: active\n---\n# L-20260201-unindexed\nUnindexed active lesson.\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    cfg.recall.lifecycle_stats_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.recall.lifecycle_stats_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "lesson:L-20260201-unindexed": {
                        "entry_id": "L-20260201-unindexed",
                        "kind": "lesson",
                        "hits": 1,
                        "first_seen_at": "2026-01-01T00:00:00Z",
                        "last_hit_at": "2026-01-01T00:00:00Z",
                        "consecutive_unused_days": 100,
                        "status": "archived",
                        "deprecated_reason": "stale telemetry",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    engine = RecallEngine(cfg)
    resp = engine.search("L-20260201-unindexed", top_k=3, lexical_only=True)
    assert [h.entry_id for h in resp.hits] == ["L-20260201-unindexed"]
    assert resp.hits[0].status == "active"


def test_session_pruning_respects_custom_lifecycle_stats_filename(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    custom_file = state_dir / "custom_lifecycle.json"
    custom_file.write_text('{"version": 1, "entries": {}}', encoding="utf-8")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=365)).timestamp()
    os.utime(custom_file, (old_ts, old_ts))

    for idx in range(MAX_STATE_FILES + 5):
        (state_dir / f"sess_{idx:03d}.json").write_text("{}", encoding="utf-8")

    save_session_state(
        state_dir,
        "sess_latest",
        {"recall_turn": 1},
        reserved_files=("custom_lifecycle.json",),
    )
    assert custom_file.is_file()
