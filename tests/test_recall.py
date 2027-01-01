from __future__ import annotations

from datetime import date
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from typing import Any

import pytest

from kymem.cli import main as cli_main
from kymem.config import KyMemConfig, load_config
from kymem.recall.bge_client import truncate_query_for_bge
from kymem.recall.hook import RecallEngine, detect_client, detect_project, run_hook_stdin
from kymem.recall.lexical import is_trivial_input
from kymem.recall.preview import (
    INLINE_TOTAL_MAX_CHARS,
    format_project_index_preview,
)
from kymem.recall.state import load_session_state, save_session_state


def _make_workspace(
    tmp_path: Path,
    *,
    enabled: bool = False,
    extra_toml: str = "",
) -> tuple[KyMemConfig, Path]:
    fake_home = tmp_path / "home"
    ws = tmp_path / "workspace"
    (ws / "lessons").mkdir(parents=True)
    (ws / "references").mkdir(parents=True)
    (ws / "projects" / "alpha").mkdir(parents=True)
    (ws / "context-state" / "active").mkdir(parents=True)

    (ws / "user-profile.md").write_text(
        "# User Profile\n<!-- comment -->\n- Prefer concise output.\n- Always run tests.\n",
        encoding="utf-8",
    )
    (ws / "projects" / "alpha" / "INDEX.md").write_text(
        "# Alpha Project\n\n## Active Snapshot\n- Current milestone: M2\n- Branch: main\n",
        encoding="utf-8",
    )
    (ws / "lessons" / "L-20260101-systemd-restart.md").write_text(
        "---\nid: L-20260101-systemd-restart\nvisibility: shared\n---\n\n"
        "# Systemd Restart\n\n## Lesson\nAlways run daemon-reload before restarting user units.\n",
        encoding="utf-8",
    )
    (ws / "lessons" / "L-20260102-proxy-relay.md").write_text(
        "---\nid: L-20260102-proxy-relay\nvisibility: shared\n---\n\n"
        "# Proxy Relay\n\n## Lesson\nUse local relay port 10820 for bulk downloads.\n",
        encoding="utf-8",
    )
    (ws / "lessons" / "L-20260103-retired-note.md").write_text(
        "---\nid: L-20260103-retired-note\n---\n\n## Lesson\nOld retired item.\n",
        encoding="utf-8",
    )
    (ws / "lessons" / "INDEX.md").write_text(
        "\n".join(
            [
                "# Lessons",
                "",
                "## Infra",
                "- [L-20260101-systemd-restart](L-20260101-systemd-restart.md) — Systemd unit reload rule `[systemd, infra]`",
                "- [L-20260102-proxy-relay](L-20260102-proxy-relay.md) — Proxy relay download guide `[proxy, relay]`",
                "",
                "## Retired",
                "- [L-20260103-retired-note](L-20260103-retired-note.md) — Retired proxy systemd note `[systemd, proxy]`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (ws / "references" / "C-deck-standards.md").write_text(
        "# Deck Standards\n\n## Summary\nKeep slides crisp with visual hierarchy.\n",
        encoding="utf-8",
    )
    (ws / "references" / "C-deck-visuals.md").write_text(
        "# Deck Visuals\n\n## Summary\nUse clean contrast and consistent palettes.\n",
        encoding="utf-8",
    )
    (ws / "references" / "INDEX.md").write_text(
        "\n".join(
            [
                "# References",
                "",
                "## Presentation",
                "- [C-deck-standards](C-deck-standards.md) — Presentation design standards `[slides, deck]`",
                "- [C-deck-visuals](C-deck-visuals.md) — Visual communication for decks `[slides, visual]`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "data").as_posix()}"',
                f'workspace = "{ws.as_posix()}"',
                "",
                "[projects]",
                'aliases = { alpha = ["AlphaRepo", "alpha-wt"] }',
                "",
                "[recall]",
                f"enabled = {'true' if enabled else 'false'}",
                f'socket = "{(tmp_path / "bge.sock").as_posix()}"',
                extra_toml,
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, env={}, home_dir=fake_home)
    return cfg, ws


class _MockBgeServer:
    """Minimal AF_UNIX NDJSON server simulating daemon.mjs for unit tests."""

    def __init__(self, handler: Any) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="kymem-bge-", dir="/tmp")
        self.sock_path = Path(self._tmpdir.name) / "bge.sock"
        self._handler = handler
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.sock_path))
        self._sock.listen(8)
        self._sock.settimeout(0.05)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.0)
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    continue
                req = json.loads(data.split(b"\n", 1)[0].decode("utf-8"))
                resp = self._handler(req)
                if resp is not None:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)
        self._tmpdir.cleanup()


def test_skip_rules_and_t3_callbacks() -> None:
    assert is_trivial_input("") is True
    assert is_trivial_input("ok!") is True
    assert is_trivial_input("好的。") is True
    assert is_trivial_input("/compact") is True
    assert is_trivial_input("hi") is True
    assert is_trivial_input("[T3 Code: agent in thread foo sent this message]") is True
    assert is_trivial_input(
        "<t3_code_instructions>rules</t3_code_instructions>\n<user_request>\n[T3 Code: relay]\n</user_request>"
    ) is True
    assert is_trivial_input("The thread you launched, xyz, finished with status ok.") is True
    assert is_trivial_input("Delegated task node:delegated-task:123 [completed].") is True
    assert is_trivial_input("CUSTOM_BOT: ping", extra_skip_prefixes=("CUSTOM_BOT:",)) is True

    # Human mentioning callback markers mid-sentence must NOT be skipped.
    assert is_trivial_input("Please check why [T3 Code: prefix was ignored here") is False
    assert is_trivial_input("Why did The thread you launched, message show up?") is False
    assert is_trivial_input("fix a/b.py") is False


def test_detect_client_and_project() -> None:
    assert detect_client({"hookEventName": "PreInvocation"}) == "antigravity"
    assert detect_client({"hook_event_name": "UserPromptSubmit"}) == "codex"
    assert detect_client({"session_id": "abc", "prompt": "hello"}) == "codex"

    mappings = (("AlphaRepo", "alpha"), ("Beta-App", "beta"))
    assert detect_project(["/work/AlphaRepo"], "", mappings) == "alpha"
    assert detect_project([], r"C:\dev\Beta-App\sub", mappings) == "beta"
    assert detect_project(["/work/Other"], "/work/Other", mappings) is None


def test_session_start_loads_profile_index_and_active_state(tmp_path: Path) -> None:
    cfg, ws = _make_workspace(tmp_path)
    repo = tmp_path / "AlphaRepo"
    (repo / ".ai-bridge").mkdir(parents=True)
    (repo / ".ai-bridge" / "ACTIVE_STATE.md").write_text(
        "---\nstatus: active\n---\n## 1. Goal\nFinish Phase 1.\n",
        encoding="utf-8",
    )
    (ws / "context-state" / "active" / "alpha.md").write_text("Fallback state\n", encoding="utf-8")

    engine = RecallEngine(cfg)
    out = engine.handle_session_start(
        {
            "hookEventName": "SessionStart",
            "conversationId": "conv-1",
            "workspacePaths": [str(repo)],
        }
    )
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Prefer concise output." in msg
    assert "Current milestone: M2" in msg
    assert "Finish Phase 1." in msg
    assert "Fallback state" not in msg


def test_session_start_skips_completed_empty_and_stale_active_state(tmp_path: Path) -> None:
    cfg, ws = _make_workspace(tmp_path)
    repo = tmp_path / "AlphaRepo"
    (repo / ".ai-bridge").mkdir(parents=True)
    (repo / ".ai-bridge" / "ACTIVE_STATE.md").write_text(
        "---\nstatus: completed\n---\nDone state\n",
        encoding="utf-8",
    )
    stale_file = ws / "context-state" / "active" / "alpha.md"
    stale_file.write_text("Stale state\n", encoding="utf-8")
    old_ts = time.time() - 200_000
    os.utime(stale_file, (old_ts, old_ts))

    engine = RecallEngine(cfg)
    out = engine.handle_session_start(
        {"hookEventName": "SessionStart", "conversationId": "conv-2", "cwd": str(repo)}
    )
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Done state" not in msg
    assert "Stale state" not in msg


def test_lexical_fallback_word_boundary_retired_and_dedup(tmp_path: Path) -> None:
    cfg, _ws = _make_workspace(tmp_path)
    engine = RecallEngine(cfg)

    # Word boundary: "system" must not match "systemd".
    res_no = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-lex",
            "lastUserInput": "Explain operating system kernel scheduling basics",
        }
    )
    assert res_no == {}

    # Matching query hits systemd lesson but skips ## Retired entry.
    res_hit = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-lex",
            "lastUserInput": "How to reload systemd unit for infra service?",
        }
    )
    msg = res_hit["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "L-20260101-systemd-restart" in msg
    assert "L-20260103-retired-note" not in msg
    assert "daemon-reload" in msg

    # Same user input hash (tool loop) skips re-injection.
    res_repeat = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-lex",
            "lastUserInput": "How to reload systemd unit for infra service?",
        }
    )
    assert res_repeat == {}

    # Different prompt matching same already-injected lesson is deduplicated.
    res_dedup = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-lex",
            "lastUserInput": "Check systemd infra reload again please",
        }
    )
    assert res_dedup == {}


def test_exact_id_resolution_and_t3_callback_skip(tmp_path: Path) -> None:
    cfg, _ws = _make_workspace(tmp_path)
    engine = RecallEngine(cfg)

    # T3 callbacks return empty.
    assert engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-id",
            "lastUserInput": "[T3 Code: agent finished L-20260101-systemd-restart]",
        }
    ) == {}
    assert engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-id",
            "lastUserInput": "The thread you launched, alpha, completed L-20260101-systemd-restart",
        }
    ) == {}

    # Exact lesson + card IDs resolve directly.
    res = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-id",
            "lastUserInput": "Please verify L-20260102-proxy-relay and C-deck-standards.",
        }
    )
    msg = res["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[exact-id] L-20260102-proxy-relay" in msg
    assert "[exact-id] C-deck-standards" in msg


def test_compaction_step_regression_and_recitation_pulse(tmp_path: Path) -> None:
    cfg, _ws = _make_workspace(tmp_path)
    repo = tmp_path / "AlphaRepo"
    (repo / ".ai-bridge").mkdir(parents=True)
    (repo / ".ai-bridge" / "ACTIVE_STATE.md").write_text(
        "\n".join(
            [
                "## 1. Current Goal",
                "- Ship KyMem Phase 1",
                "## 2. Ignored Middle",
                "- Should not appear in recitation",
                "## 5. Dead Ends",
                "- Avoid external vector DB",
                "## 6. Next Step",
                "- Run full pytest",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    engine = RecallEngine(cfg)
    engine.handle_session_start(
        {"hookEventName": "SessionStart", "conversationId": "conv-c", "cwd": str(repo)}
    )

    # First turn at step 10 injects lesson.
    first = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-c",
            "cwd": str(repo),
            "initialNumSteps": 10,
            "invocationNum": 1,
            "lastUserInput": "Review L-20260102-proxy-relay rules",
        }
    )
    assert "L-20260102-proxy-relay" in first["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Invocation 8 with trivial "continue" still emits Recitation Pulse (only §1/5/6).
    pulse = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-c",
            "cwd": str(repo),
            "initialNumSteps": 18,
            "invocationNum": 8,
            "lastUserInput": "continue",
        }
    )
    pulse_msg = pulse["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Recitation Pulse" in pulse_msg
    assert "Ship KyMem Phase 1" in pulse_msg
    assert "Avoid external vector DB" in pulse_msg
    assert "Should not appear in recitation" not in pulse_msg

    # Same invocationNum does not re-fire pulse.
    assert engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-c",
            "cwd": str(repo),
            "initialNumSteps": 18,
            "invocationNum": 8,
            "lastUserInput": "continue",
        }
    ) == {}

    # Step regression (18 -> 3) triggers compaction recovery & resets dedup.
    recovered = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-c",
            "cwd": str(repo),
            "initialNumSteps": 3,
            "invocationNum": 9,
            "lastUserInput": "Review L-20260102-proxy-relay rules",
        }
    )
    rec_msg = recovered["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Post-Compaction Recovery" in rec_msg
    assert "Post-Compaction Profile" in rec_msg
    assert "L-20260102-proxy-relay" in rec_msg


def test_transcript_checkpoint_incremental_scan_and_profile_hot_update(tmp_path: Path) -> None:
    cfg, ws = _make_workspace(tmp_path)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text('{"type":"user"}\n', encoding="utf-8")

    engine = RecallEngine(cfg)
    engine.handle_session_start(
        {
            "hookEventName": "SessionStart",
            "conversationId": "conv-tr",
            "transcriptPath": str(transcript),
        }
    )

    # Modify user-profile.md mid-session -> re-injected once.
    (ws / "user-profile.md").write_text("- Updated preference rule.\n", encoding="utf-8")
    upd = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-tr",
            "transcriptPath": str(transcript),
            "lastUserInput": "continue",
        }
    )
    assert "Updated preference rule." in upd["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Append malformed line + incomplete trailing line (no newline) -> ignored safely.
    with transcript.open("a", encoding="utf-8") as fh:
        fh.write("not-json\n")
        fh.write('{"type":"CHECKPOINT"')
    assert engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-tr",
            "transcriptPath": str(transcript),
            "lastUserInput": "continue",
        }
    ) == {}

    # Complete the line with newline -> triggers post-compaction recovery!
    with transcript.open("a", encoding="utf-8") as fh:
        fh.write("}\n")
    ckpt = engine.handle_pre_invocation(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-tr",
            "transcriptPath": str(transcript),
            "lastUserInput": "continue",
        }
    )
    assert "Post-Compaction Profile" in ckpt["injectSteps"][0]["systemMessage"]["systemMessage"]


def test_codex_lifecycle_protocol_and_turn_recitation(tmp_path: Path) -> None:
    cfg, _ws = _make_workspace(tmp_path, extra_toml="recite_every_n = 2\n")
    repo = tmp_path / "AlphaRepo"
    (repo / ".ai-bridge").mkdir(parents=True)
    (repo / ".ai-bridge" / "ACTIVE_STATE.md").write_text("## 1. Goal\nCodex goal.\n", encoding="utf-8")
    transcript = tmp_path / "codex.jsonl"
    transcript.write_text("", encoding="utf-8")

    engine = RecallEngine(cfg)
    ss = engine.handle_session_start(
        {
            "hook_event_name": "SessionStart",
            "session_id": "codex-1",
            "cwd": str(repo),
            "transcript_path": str(transcript),
        }
    )
    assert ss["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "Codex goal." in ss["hookSpecificOutput"]["additionalContext"]

    # Turn 1
    t1 = engine.handle_pre_invocation(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "codex-1",
            "cwd": str(repo),
            "transcript_path": str(transcript),
            "prompt": "Check presentation slides deck standards",
        }
    )
    assert t1["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "[local-ref]" in t1["hookSpecificOutput"]["additionalContext"]

    # Turn 2 triggers recite pulse (recite_every_n = 2).
    t2 = engine.handle_pre_invocation(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "codex-1",
            "cwd": str(repo),
            "transcript_path": str(transcript),
            "prompt": "another prompt to advance turn count",
        }
    )
    assert "Recitation Pulse" in t2["hookSpecificOutput"]["additionalContext"]

    # Codex event_msg/context_compacted triggers compaction recovery.
    with transcript.open("a", encoding="utf-8") as fh:
        fh.write('{"type":"event_msg","payload":{"type":"context_compacted"}}\n')
    t3 = engine.handle_pre_invocation(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "codex-1",
            "cwd": str(repo),
            "transcript_path": str(transcript),
            "prompt": "continue",
        }
    )
    assert "Post-Compaction Recovery" in t3["hookSpecificOutput"]["additionalContext"]


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX required")
def test_mock_bge_daemon_paired_entries_refresh_guard_and_inline_budget(tmp_path: Path) -> None:
    _, ws = _make_workspace(tmp_path)

    # Create a long lesson to verify inline budget cap (1100 chars total).
    (ws / "lessons" / "L-20260110-long-a.md").write_text(
        "## Lesson\n" + ("A" * 500) + "\n", encoding="utf-8"
    )
    (ws / "lessons" / "L-20260111-long-b.md").write_text(
        "## Lesson\n" + ("B" * 500) + "\n", encoding="utf-8"
    )
    (ws / "lessons" / "L-20260112-long-c.md").write_text(
        "## Lesson\n" + ("C" * 500) + "\n", encoding="utf-8"
    )
    (ws / "lessons" / "L-20260113-long-d.md").write_text(
        "## Lesson\n" + ("D" * 500) + "\n", encoding="utf-8"
    )

    def _handler(req: dict[str, Any]) -> dict[str, Any]:
        if req.get("op") == "health":
            return {"ok": True, "degraded": False, "pid": os.getpid()}
        q = req.get("query", "")
        if "deck" in q:
            return {
                "ok": True,
                "degraded": False,
                "hits": [
                    {
                        "id": "C-deck-standards",
                        "kind": "ref",
                        "key": "card:C-deck-standards",
                        "title": "Presentation design standards",
                        "target": str(ws / "references" / "C-deck-standards.md"),
                        "score": 0.85,
                        "high_confidence": True,
                    }
                ],
            }
        return {
            "ok": True,
            "degraded": False,
            "hits": [
                {
                    "id": f"L-2026011{i}-long-{ch}",
                    "kind": "lesson",
                    "key": f"lesson:L-2026011{i}-long-{ch}",
                    "title": f"Long {ch}",
                    "target": str(ws / "lessons" / f"L-2026011{i}-long-{ch}.md"),
                    "score": 0.88 - i * 0.01,
                    "high_confidence": True,
                }
                for i, ch in enumerate(("a", "b", "c", "d"))
            ],
        }

    srv = _MockBgeServer(_handler)
    try:
        cfg_file = tmp_path / "bge_cfg.toml"
        cfg_file.write_text(
            "\n".join(
                [
                    "[paths]",
                    f'home = "{(tmp_path / "bge-data").as_posix()}"',
                    f'workspace = "{ws.as_posix()}"',
                    "",
                    "[projects]",
                    'aliases = { alpha = ["AlphaRepo"] }',
                    "",
                    "[recall]",
                    "enabled = true",
                    "refresh_interval_turns = 2",
                    f'socket = "{srv.sock_path.as_posix()}"',
                    'paired_entries = [["C-deck-standards", "C-deck-visuals"]]',
                    "",
                    "[recall.live_state_guards.alpha]",
                    'title = "Check live agent status before trusting old records"',
                    'target = "AlphaRepo/.ai-bridge/ACTIVE_STATE.md"',
                ]
            ),
            encoding="utf-8",
        )
        cfg = load_config(cfg_file, env={}, home_dir=tmp_path / "h")
        engine = RecallEngine(cfg)

        # 1. Paired entry completion + live-state guard on alpha.
        r1 = engine.handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-bge",
                "cwd": "/work/AlphaRepo",
                "lastUserInput": "Need deck formatting checklist",
            }
        )
        msg1 = r1["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "C-deck-standards" in msg1
        assert "C-deck-visuals" in msg1
        assert "[live-state]" in msg1

        # 2. Legacy list injected_keys migration + refresh interval.
        st = load_session_state(cfg.recall.state_dir, "conv-bge")
        st["injected_keys"] = ["card:C-deck-standards"]
        st["recall_turn"] = 5
        st["refreshed_keys"] = []
        save_session_state(cfg.recall.state_dir, "conv-bge", st)

        r2 = engine.handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-bge",
                "lastUserInput": "Need deck formatting checklist again",
            }
        )
        msg2 = r2["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[bge:0.85|refresh]" in msg2

        # 3. Full 4 candidates keep live-state guard in slot 4 & cap total inline <= 1100 chars.
        r3 = engine.handle_pre_invocation(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-budget",
                "cwd": "/work/AlphaRepo",
                "lastUserInput": "Fetch four very long lessons for budget test",
            }
        )
        msg3 = r3["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[live-state]" in msg3
        inline_chars = sum(
            len(line.strip()[2:])
            for line in msg3.splitlines()
            if line.strip().startswith("> ")
        )
        assert inline_chars <= INLINE_TOTAL_MAX_CHARS
    finally:
        srv.close()


def test_fail_open_on_regular_file_socket_and_huge_prompt_truncation(tmp_path: Path) -> None:
    cfg, _ws = _make_workspace(tmp_path, enabled=True)
    # Put a regular file at socket path: client must NOT unlink it and must fail-open to lexical.
    cfg.recall_socket.write_text("not-a-socket", encoding="utf-8")

    engine = RecallEngine(cfg)
    resp = engine.search("systemd infra reload", allow_spawn=False)
    assert cfg.recall_socket.is_file()
    assert resp.backend == "lexical"
    assert any(h.entry_id == "L-20260101-systemd-restart" for h in resp.hits)

    # 70KB prompt truncation stays strictly <= 480 chars and preserves head + tail.
    huge = "HEAD_LINE_IMPORTANT\n" + ("middle filler line\n" * 4000) + "TAIL_LINE_CRITICAL\n"
    assert len(huge) > 70_000
    truncated = truncate_query_for_bge(huge, max_chars=480)
    assert len(truncated) <= 480
    assert "HEAD_LINE_IMPORTANT" in truncated
    assert "TAIL_LINE_CRITICAL" in truncated


def test_project_index_preview_invariants() -> None:
    # 1. Active Snapshot priority.
    with_snap = "# Title\n\n## Active Snapshot\n- Live fact\n\n## Archive\n" + ("x\n" * 200)
    assert format_project_index_preview(with_snap, max_chars=1200) == "## Active Snapshot\n- Live fact"

    # 2. Short file preserved verbatim.
    short = "# Proj\n- `guide.md` — short pointer\n"
    assert format_project_index_preview(short, max_chars=1200) == short.strip()

    # 3. Large index: newest valid non-future dates float to top, superseded excluded,
    #    top-level .md pointers protected, strictly <= max_chars with truncation footer.
    lines = ["# Large Project"]
    for i in range(5):
        lines.append(f"- `doc-{i}.md` — Top-level routing pointer {i}")
    lines.append("- ~~2026-06-01 — Old superseded item~~")
    lines.append("- **2026-06-02 (superseded)** — Should not appear")
    lines.append("- 2099-01-01 — Future invalid date should not top-rank")
    lines.append("- 2026-02-31 — Calendar invalid date")
    lines.append("- 2026-05-01 — Older log entry " + ("z" * 120))
    lines.append("- 2026-06-15 — Newest valid milestone " + ("y" * 120))
    for i in range(25):
        lines.append(f"- 2026-01-{1 + (i % 28):02d} — Historical record {i} " + ("w" * 80))

    big = "\n".join(lines)
    preview = format_project_index_preview(big, max_chars=1200, today=date(2026, 7, 1))
    assert len(preview) <= 1200
    assert "[已截断：" in preview
    assert "Newest valid milestone" in preview
    assert "Old superseded item" not in preview
    assert "Should not appear" not in preview
    for i in range(5):
        assert f"doc-{i}.md" in preview

    # 4. Single ultra-long line still strictly respects max_chars.
    ultra = "# Title\n- 2026-06-01 — " + ("A" * 2000)
    assert len(format_project_index_preview(ultra, max_chars=400, today=date(2026, 7, 1))) <= 400


def test_run_hook_stdin_fail_open_and_cli_search(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg, _ws = _make_workspace(tmp_path)

    out = io.StringIO()
    code = run_hook_stdin(cfg, stdin=io.StringIO("{broken json"), stdout=out)
    assert code == 0
    assert json.loads(out.getvalue()) == {}

    code2 = cli_main(
        ["--config", str(cfg.config_path), "search", "proxy relay", "--lexical-only", "--json"]
    )
    assert code2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "lexical"
    assert any(h["entry_id"] == "L-20260102-proxy-relay" for h in payload["hits"])


def test_bundled_daemon_build_cache_empty_corpus_runs_without_transformers(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from kymem.recall import bundled_daemon_path

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available in PATH")

    daemon_js = bundled_daemon_path()
    assert daemon_js.is_file()

    ws = tmp_path / "ws"
    (ws / "lessons").mkdir(parents=True)
    (ws / "references").mkdir(parents=True)
    (ws / "lessons" / "INDEX.md").write_text("# Lessons\n", encoding="utf-8")
    (ws / "references" / "INDEX.md").write_text("# Refs\n", encoding="utf-8")
    vectors_out = tmp_path / "cache" / "vectors.json"

    env = {
        **os.environ,
        "KYMEM_HOME": str(tmp_path / "data"),
        "KYMEM_WORKSPACE": str(ws),
        "KYMEM_RECALL_VECTORS_PATH": str(vectors_out),
        "KYMEM_RECALL_LOG_PATH": str(tmp_path / "daemon.log"),
    }
    proc = subprocess.run(
        [node_bin, str(daemon_js), "--build-cache"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"daemon --build-cache failed: {proc.stderr}"
    assert vectors_out.is_file()
    data = json.loads(vectors_out.read_text(encoding="utf-8"))
    assert data["schema_version"] == 3
    assert data["items"] == []
    assert data["sinks"] == []


def test_cli_hook_recall_fails_open_on_missing_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO('{"hookEventName":"PreInvocation","lastUserInput":"hello"}'))
    code = cli_main(["--config", str(tmp_path / "does-not-exist.toml"), "hook", "recall"])
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_daemon_default_index_path_aligns_with_config(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from kymem.recall import bundled_daemon_path

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available in PATH")

    kymem_home = tmp_path / "kymem-home"
    ws = kymem_home / "workspace"
    (ws / "lessons").mkdir(parents=True)
    (ws / "references").mkdir(parents=True)
    (ws / "lessons" / "INDEX.md").write_text("# Lessons\n", encoding="utf-8")
    (ws / "references" / "INDEX.md").write_text("# Refs\n", encoding="utf-8")

    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path / "fake-home"),
        "KYMEM_HOME": str(kymem_home),
    }
    proc = subprocess.run(
        [node_bin, str(bundled_daemon_path()), "--build-cache"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"daemon --build-cache failed: {proc.stderr}"
    cfg = load_config(env=env, home_dir=tmp_path / "fake-home")
    assert cfg.recall_index.is_file()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX required")
def test_search_falls_back_to_lexical_when_bge_returns_empty_hits(tmp_path: Path) -> None:
    _, ws = _make_workspace(tmp_path)
    srv = _MockBgeServer(lambda _req: {"ok": True, "degraded": False, "hits": []})
    try:
        cfg_file = tmp_path / "empty_bge.toml"
        cfg_file.write_text(
            "\n".join(
                [
                    "[paths]",
                    f'home = "{(tmp_path / "d").as_posix()}"',
                    f'workspace = "{ws.as_posix()}"',
                    "",
                    "[recall]",
                    "enabled = true",
                    f'socket = "{srv.sock_path.as_posix()}"',
                ]
            ),
            encoding="utf-8",
        )
        cfg = load_config(cfg_file, env={}, home_dir=tmp_path / "h")
        resp = RecallEngine(cfg).search("proxy", allow_spawn=False)
        assert resp.backend == "bge+lexical"
        assert any(h.entry_id == "L-20260102-proxy-relay" for h in resp.hits)
    finally:
        srv.close()
