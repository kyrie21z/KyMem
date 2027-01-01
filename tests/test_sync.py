from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess

from kymem.cli import main as cli_main
from kymem.config import load_config
from kymem.sync import (
    PeerSyncEngine,
    check_freshness,
    collect_current_state,
    decide_peer_action,
    publication_issues,
    redact_machine_paths,
)


def _git(repo: Path, *args: str) -> None:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"


def _init_git_repo(path: Path, *, email: str = "dev" + "@" + "users.noreply.github.com") -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.name", "Test User")
    _git(path, "config", "user.email", email)


def test_privacy_gate_and_path_redaction() -> None:
    clean = "---\nid: L-20260101-ok\nvisibility: shared\n---\nUse /" + "home" + "/user/notes and 127.0.0.1 and 192.0.2.10.\n"
    assert publication_issues(clean, document=True) == []

    local_only = "---\nid: L-20260101-priv\nvisibility: private\n---\nHello\n"
    assert publication_issues(local_only, document=True) == ["visibility-not-shared"]

    leaky = (
        "---\nid: L-20260101-bad\nvisibility: shared\n---\n"
        + "/" + "home" + "/alice/secret.txt\n"
        + "alice" + "@" + "corp.invalid\n"
        + "sk-" + ("a" * 24) + "\n"
        + ".".join(["10", "0", "0", "9"]) + "\n"
        + "private_notes: hidden\n"
    )
    issues = set(publication_issues(leaky, document=True))
    assert {
        "credential",
        "personal-machine-path",
        "personal-contact",
        "private-field",
        "private-network-address",
    } <= issues

    cgnat_doc = "---\nid: L-20260101-cgnat\nvisibility: shared\n---\nMesh " + ".".join(["100", "101", "20", "30"]) + "\n"
    assert "private-network-address" in publication_issues(cgnat_doc, document=True)

    redacted = redact_machine_paths(
        "Unix /" + "home" + "/alice/proj and WSL /mnt/c/Users/alice/doc and placeholder /" + "home" + "/user/ok"
    )
    assert "${LOCAL_HOME}/proj" in redacted
    assert "${WINDOWS_USER_HOME}/doc" in redacted
    assert "/" + "home" + "/user/ok" in redacted


def test_peer_decision_state_machine() -> None:
    assert decide_peer_action({"repo": "a", "git": "a"}, "a", ("repo", "git")).action == "noop"

    # New doc propagates without baseline.
    d_new = decide_peer_action({"repo": "a", "git": None}, None, ("repo", "git"))
    assert d_new.action == "copy" and d_new.source == "repo" and d_new.targets == ("git",)

    # Missing side after prior baseline -> deletion-held!
    d_del = decide_peer_action({"repo": "a", "git": None}, "a", ("repo", "git"))
    assert d_del.action == "deletion-held"

    # Single-sided edit propagates.
    d_upd = decide_peer_action({"repo": "b", "git": "a"}, "a", ("repo", "git"))
    assert d_upd.action == "copy" and d_upd.source == "repo" and d_upd.targets == ("git",)

    # Divergent edits -> conflict.
    d_conf = decide_peer_action({"repo": "b", "git": "c"}, "a", ("repo", "git"))
    assert d_conf.action == "conflict"

    # Force resolve picks requested side.
    d_force = decide_peer_action({"repo": "b", "git": "c"}, "a", ("repo", "git"), force_keep="git")
    assert d_force.action == "copy" and d_force.source == "git" and d_force.targets == ("repo",)


def test_peer_sync_engine_e2e_sync_conflict_resolve_and_exports(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    _init_git_repo(ws)
    (ws / "lessons").mkdir()
    (ws / "agent-guides").mkdir()
    (ws / "KB_USAGE.md").write_text(
        "# Usage\nPath /" + "home" + "/alice/work\n",
        encoding="utf-8",
    )
    (ws / "agent-guides" / "kb-query.md").write_text("# Query\n", encoding="utf-8")

    shared_lesson = (
        "---\nid: L-20260101-shared\nvisibility: shared\ntitle: Shared rule\n---\n\nBody v1.\n"
    )
    private_lesson = (
        "---\nid: L-20260102-local\nvisibility: private\ntitle: Local only\n---\n\nSecret.\n"
    )
    (ws / "lessons" / "L-20260101-shared.md").write_text(shared_lesson, encoding="utf-8")
    (ws / "lessons" / "L-20260102-local.md").write_text(private_lesson, encoding="utf-8")
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "init workspace")

    publisher = tmp_path / "publisher"
    _init_git_repo(publisher)
    (publisher / "lessons").mkdir()
    (publisher / "README.md").write_text("# Publisher\n", encoding="utf-8")
    _git(publisher, "add", ".")
    _git(publisher, "commit", "-m", "init publisher")

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "data").as_posix()}"',
                f'workspace = "{ws.as_posix()}"',
                "",
                "[rules]",
                'guides = ["kb-query.md"]',
                "",
                "[sync]",
                f'publisher_repo = "{publisher.as_posix()}"',
                "require_private_remote = false",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, env={}, home_dir=tmp_path / "h")
    engine = PeerSyncEngine(cfg)

    # Dry-run makes no writes.
    dry_code, dry_rep = engine.run(dry_run=True, fetch=False, push=False)
    assert dry_code == 0
    assert not (publisher / "lessons" / "L-20260101-shared.md").exists()
    assert "L-20260102-local" in dry_rep["local_only"]

    # Real sync copies shared lesson, exports redacted KB_USAGE.md, skips private lesson.
    code, rep = engine.run(dry_run=False, fetch=False, push=False)
    assert code == 0
    assert (publisher / "lessons" / "L-20260101-shared.md").is_file()
    assert not (publisher / "lessons" / "L-20260102-local.md").exists()
    exported_usage = (publisher / "rules" / "KB_USAGE.md").read_text(encoding="utf-8")
    assert "${LOCAL_HOME}/work" in exported_usage
    assert rep["commit"]

    # Divergent edit triggers exit code 3 + conflict dump; resolve --keep repo converges.
    (ws / "lessons" / "L-20260101-shared.md").write_text(
        "---\nid: L-20260101-shared\nvisibility: shared\ntitle: Shared rule\n---\n\nRepo v2.\n",
        encoding="utf-8",
    )
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "edit repo")

    (publisher / "lessons" / "L-20260101-shared.md").write_text(
        "---\nid: L-20260101-shared\nvisibility: shared\ntitle: Shared rule\n---\n\nGit v2.\n",
        encoding="utf-8",
    )
    _git(publisher, "add", ".")
    _git(publisher, "commit", "-m", "edit git")

    c_code, c_rep = engine.run(dry_run=False, fetch=False, push=False)
    assert c_code == 3
    assert len(c_rep["conflicts"]) == 1
    assert Path(c_rep["conflicts"][0]["dump"]).is_dir()

    r_code, _r_rep = engine.resolve("lessons:L-20260101-shared", keep="repo", push=False)
    assert r_code == 0
    assert "Repo v2." in (publisher / "lessons" / "L-20260101-shared.md").read_text(encoding="utf-8")

    # Baseline command records lesson count.
    base_res = engine.baseline(source="repo")
    assert base_res["recorded"] == 2


def test_freshness_check_and_cli_state(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj_root = tmp_path / "proj"
    (proj_root / "registry" / "v1").mkdir(parents=True)
    (proj_root / "registry" / "current").symlink_to(proj_root / "registry" / "v1")
    (proj_root / "docs" / "research" / "records").mkdir(parents=True)
    (proj_root / "docs" / "research" / "records" / "R-01.md").write_text(
        '{"recorded_at": "2026-12-01T00:00:00Z", "title": "Eval run 1"}\n',
        encoding="utf-8",
    )
    (proj_root / ".ai-bridge" / "task1").mkdir(parents=True)
    (proj_root / ".ai-bridge" / "task1" / "agent-status.md").write_text(
        "# Task 1\nRunning cleanly.\n",
        encoding="utf-8",
    )

    vectors = tmp_path / "vectors.json"
    vectors.write_text("{}", encoding="utf-8")
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (audit_dir / "peer-last-sync.json").write_text(
        json.dumps({"utc": now_iso, "remote": "", "actions": [], "conflicts": []}),
        encoding="utf-8",
    )

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "data").as_posix()}"',
                "",
                "[recall]",
                f'index = "{vectors.as_posix()}"',
                "",
                "[sync]",
                f'audit_dir = "{audit_dir.as_posix()}"',
                f'project_root = "{proj_root.as_posix()}"',
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, env={}, home_dir=tmp_path / "h")

    snap = collect_current_state(cfg)
    assert snap["registry"]["target_exists"] is True
    assert snap["records"][0]["title"] == "Eval run 1"
    assert snap["handoff"]["summary"] == "Running cleanly."

    rep_ok = check_freshness(cfg)
    assert rep_ok.ok is True

    # CLI --check returns 0 when healthy.
    assert cli_main(["--config", str(cfg_file), "sync", "state", "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # Stale peer-last-sync.json causes --check to fail with exit 1.
    stale_iso = (datetime.now(timezone.utc) - timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (audit_dir / "peer-last-sync.json").write_text(json.dumps({"utc": stale_iso}), encoding="utf-8")
    assert cli_main(["--config", str(cfg_file), "sync", "state", "--check"]) == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["ok"] is False
    assert any("stale" in p for p in out_fail["problems"])


def test_sync_cli_parent_flags_preserved_across_subcommands() -> None:
    from kymem.cli import _build_parser

    parser = _build_parser()
    parsed_run = parser.parse_args(["sync", "--dry-run", "--no-fetch", "--no-push", "run"])
    assert parsed_run.dry_run is True
    assert parsed_run.no_fetch is True
    assert parsed_run.no_push is True

    parsed_res = parser.parse_args(["sync", "--no-push", "resolve", "lessons:L-1", "--keep", "repo"])
    assert parsed_res.no_push is True
