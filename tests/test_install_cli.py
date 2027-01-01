from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from kymem.cli import main as cli_main
from kymem.config import load_config
from kymem.install import install_client_hooks


def test_install_dry_run_backup_idempotency_and_shim_execution(
    tmp_path: Path,
    capsys,
) -> None:
    ws = tmp_path / "workspace"
    (ws / "lessons").mkdir(parents=True)
    (ws / "lessons" / "L-20260101-demo.md").write_text(
        "## Lesson\nUse thin shims for client hooks.\n", encoding="utf-8"
    )
    (ws / "lessons" / "INDEX.md").write_text(
        "## Infra\n- [L-20260101-demo](L-20260101-demo.md) — Thin shim hook rule `[shim, hook]`\n",
        encoding="utf-8",
    )

    hooks_dir = tmp_path / "client-hooks"
    hooks_dir.mkdir()
    legacy_file = hooks_dir / "legacy_hook.py"
    legacy_file.write_text("# old un-managed hook\n", encoding="utf-8")

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "data").as_posix()}"',
                f'workspace = "{ws.as_posix()}"',
                f'hooks = "{hooks_dir.as_posix()}"',
                "",
                "[recall]",
                "enabled = false",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, env={}, home_dir=tmp_path / "h")

    # 1. Dry-run leaves disk untouched.
    dry = install_client_hooks(
        cfg,
        client="antigravity",
        compat_aliases=("legacy_hook.py",),
        dry_run=True,
    )
    assert dry.dry_run is True
    assert legacy_file.read_text(encoding="utf-8") == "# old un-managed hook\n"
    assert not (hooks_dir / "kymem_recall_hook.py").exists()

    # 2. Apply creates shims and backs up pre-existing non-managed legacy_hook.py.
    code = cli_main(
        [
            "--config",
            str(cfg_file),
            "install",
            "--client",
            "antigravity",
            "--compat-alias",
            "legacy_hook.py",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    actions_by_name = {Path(a["path"]).name: a for a in payload["actions"]}
    assert actions_by_name["kymem_recall_hook.py"]["action"] == "create"
    assert actions_by_name["bge_recall_daemon.mjs"]["action"] == "create"
    assert actions_by_name["legacy_hook.py"]["action"] == "update"
    backup_path = Path(actions_by_name["legacy_hook.py"]["backup_path"])
    assert backup_path.is_file()
    assert backup_path.read_text(encoding="utf-8") == "# old un-managed hook\n"

    # 3. Second install is idempotent with zero new backups.
    second = install_client_hooks(
        cfg,
        client="antigravity",
        compat_aliases=("legacy_hook.py",),
        dry_run=False,
    )
    assert all(a.action == "unchanged" for a in second.actions)

    # 4. Execute installed shim in a real subprocess (without PYTHONPATH) to verify forwarding!
    shim_path = hooks_dir / "legacy_hook.py"
    skip_proc = subprocess.run(
        [sys.executable, str(shim_path)],
        input=json.dumps(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "subproc-1",
                "lastUserInput": "The thread you launched, worker-1, completed.",
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(skip_proc.stdout) == {}

    hit_proc = subprocess.run(
        [sys.executable, str(shim_path)],
        input=json.dumps(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "subproc-2",
                "lastUserInput": "How does the thin shim hook rule work?",
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    hit_out = json.loads(hit_proc.stdout)
    assert "L-20260101-demo" in hit_out["injectSteps"][0]["systemMessage"]["systemMessage"]


def test_install_codex_client(tmp_path: Path) -> None:
    cfg = load_config(env={"KYMEM_HOME": str(tmp_path / "data")}, home_dir=tmp_path / "home")
    codex_dir = tmp_path / "codex-hooks"
    rep = install_client_hooks(cfg, client="codex", target_dir=codex_dir, dry_run=False)
    assert len(rep.actions) == 1
    assert (codex_dir / "kymem_recall_hook.py").is_file()


def test_install_avoids_self_import_deadlock_when_daemon_bin_matches_dest(tmp_path: Path) -> None:
    hooks_dir = tmp_path / "hooks"
    hooks_dir.mkdir()
    existing_daemon = hooks_dir / "bge_recall_daemon.mjs"
    existing_daemon.write_text("// legacy daemon\n", encoding="utf-8")

    cfg = load_config(
        env={
            "KYMEM_HOME": str(tmp_path / "data"),
            "KYMEM_HOOKS_DIR": str(hooks_dir),
            "KYMEM_RECALL_DAEMON_BIN": str(existing_daemon),
        },
        home_dir=tmp_path / "home",
    )
    rep = install_client_hooks(cfg, client="antigravity", dry_run=False)
    daemon_action = next(a for a in rep.actions if Path(a.path).name == "bge_recall_daemon.mjs")
    assert Path(daemon_action.target).resolve() != existing_daemon.resolve()
    assert Path(daemon_action.target).name == "daemon.mjs"
    content = existing_daemon.read_text(encoding="utf-8")
    assert str(existing_daemon) not in content
