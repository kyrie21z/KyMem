from __future__ import annotations

import json
from pathlib import Path
import pytest

from kymem.cli import main as cli_main
from kymem.config import load_config
from kymem.rules import install_rules


def _setup_rules_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws = tmp_path / "workspace"
    (ws / "agent-guides").mkdir(parents=True)
    entry_path = ws / "AGENTS.md"
    entry_path.write_text(
        f"# Shared Agent Rules\n\nCanonical local rules: `{entry_path}` and its\n`agent-guides/` directory.\n"
        "Resolve guide paths against the canonical directory.\n",
        encoding="utf-8",
    )
    (ws / "GEMINI.overrides.md").write_text("## Gemini Extra\n- Stay concise.\n", encoding="utf-8")
    (ws / "agent-guides" / "kb-query.md").write_text("# KB Query Guide\n", encoding="utf-8")

    local_home = tmp_path / "local-home"
    local_home.mkdir()
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "data").as_posix()}"',
                f'workspace = "{ws.as_posix()}"',
                "",
                "[rules]",
                f'local_home = "{local_home.as_posix()}"',
                'guides = ["kb-query.md"]',
            ]
        ),
        encoding="utf-8",
    )
    return cfg_file, ws, local_home


def test_rules_install_dry_run_apply_and_idempotency(tmp_path: Path) -> None:
    cfg_file, ws, local_home = _setup_rules_workspace(tmp_path)
    cfg = load_config(cfg_file, env={}, home_dir=local_home)

    dry = install_rules(cfg.rules, dry_run=True)
    assert dry.dry_run is True
    assert len(dry.changed) == 5
    assert not (local_home / ".gemini" / "GEMINI.md").exists()

    applied = install_rules(cfg.rules, dry_run=False)
    assert applied.dry_run is False
    assert len(applied.changed) == 5
    assert (local_home / ".cursor" / "rules" / "00-shared-kb.mdc").is_file()
    assert (local_home / ".codex" / "AGENTS.md").is_symlink()
    assert (local_home / "AGENTS.md").is_symlink()
    gemini_text = (local_home / ".gemini" / "GEMINI.md").read_text(encoding="utf-8")
    assert "Gemini Extra" in gemini_text
    assert f"@{ws / 'AGENTS.md'}" in (local_home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8")

    # Second run is completely idempotent.
    second = install_rules(cfg.rules, dry_run=False)
    assert second.changed == ()


def test_rules_install_refuses_manual_edit_and_bad_claude_file(tmp_path: Path) -> None:
    cfg_file, _ws, local_home = _setup_rules_workspace(tmp_path)
    cfg = load_config(cfg_file, env={}, home_dir=local_home)
    install_rules(cfg.rules, dry_run=False)

    # Simulate manual edit to managed GEMINI.md + source update -> must refuse overwrite.
    (local_home / ".gemini" / "GEMINI.md").write_text("Manual user edit\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manually modified"):
        install_rules(cfg.rules, dry_run=False)

    # Existing CLAUDE.md without @include must fail preflight.
    (local_home / ".claude" / "CLAUDE.md").write_text("# Custom claude\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not reference"):
        install_rules(cfg.rules, dry_run=True)


def test_rules_install_windows_rendering_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_file, ws, local_home = _setup_rules_workspace(tmp_path)
    win_home = tmp_path / "win-home"
    win_home.mkdir()

    win_native = "C:" + "/Users/" + "example"
    with cfg_file.open("a", encoding="utf-8") as fh:
        fh.write(
            "\n".join(
                [
                    "",
                    f'windows_home = "{win_home.as_posix()}"',
                    f'windows_native_home = "{win_native}"',
                    'windows_source_uri = "//wsl.localhost/Ubuntu/workspace"',
                ]
            )
            + "\n"
        )

    code = cli_main(["--config", str(cfg_file), "rules", "install", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is False
    assert (win_home / ".agent-rules" / "agent-guides" / "kb-query.md").is_file()
    win_entry = (win_home / ".agent-rules" / "AGENTS.md").read_text(encoding="utf-8")
    assert "//wsl.localhost/Ubuntu/workspace/AGENTS.md" in win_entry
    assert f"{win_native}/.agent-rules/agent-guides" in win_entry
