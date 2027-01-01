from __future__ import annotations

from pathlib import Path
import pytest

from kymem.config import ConfigError, load_config


def test_defaults_without_config_file(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    cfg = load_config(env={}, home_dir=fake_home)

    expected_home = fake_home / ".local" / "share" / "kymem"
    assert cfg.config_path == fake_home / ".config" / "kymem" / "config.toml"
    assert cfg.config_exists is False
    assert cfg.home == expected_home
    assert cfg.workspace_dir == expected_home / "workspace"
    assert cfg.hooks_dir == expected_home / "hooks"
    assert cfg.recall_socket == expected_home / "recall" / "bge.sock"
    assert cfg.recall_index == expected_home / "recall" / "index.bin"
    assert cfg.recall_daemon_bin is None
    assert all(source == "default" for source in cfg.sources.values())


def test_xdg_defaults_are_respected(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-cfg"),
        "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
    }
    cfg = load_config(env=env, home_dir=fake_home)

    assert cfg.config_path == tmp_path / "xdg-cfg" / "kymem" / "config.toml"
    assert cfg.home == tmp_path / "xdg-data" / "kymem"
    assert cfg.workspace_dir == tmp_path / "xdg-data" / "kymem" / "workspace"


def test_toml_loading_relative_resolution_and_tilde_expansion(tmp_path: Path) -> None:
    fake_home = tmp_path / "userhome"
    cfg_dir = tmp_path / "etc" / "kymem"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                'home = "../data-root"',
                'workspace = "notes"',
                'hooks = "~/custom-hooks"',
                "",
                "[recall]",
                'socket = "run/bge.sock"',
                'index = "$CUSTOM_INDEX_DIR/vectors.bin"',
                'daemon_bin = "bin/daemon"',
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(
        cfg_file,
        env={"CUSTOM_INDEX_DIR": str(tmp_path / "idx")},
        home_dir=fake_home,
    )

    expected_home = tmp_path / "etc" / "data-root"
    assert cfg.config_exists is True
    assert cfg.sources["config_path"] == "cli"
    assert cfg.home == expected_home
    assert cfg.sources["home"] == "file"
    assert cfg.workspace_dir == expected_home / "notes"
    assert cfg.hooks_dir == fake_home / "custom-hooks"
    assert cfg.recall_socket == expected_home / "run" / "bge.sock"
    assert cfg.recall_index == tmp_path / "idx" / "vectors.bin"
    assert cfg.recall_daemon_bin == expected_home / "bin" / "daemon"


def test_env_vars_override_toml_and_defaults(tmp_path: Path) -> None:
    fake_home = tmp_path / "userhome"
    cfg_file = tmp_path / "kymem.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "file-home").as_posix()}"',
                'workspace = "from-file"',
                "",
                "[recall]",
                'socket = "from-file.sock"',
                'daemon_bin = "from-file-bin"',
            ]
        ),
        encoding="utf-8",
    )

    env = {
        "KYMEM_CONFIG": str(cfg_file),
        "KYMEM_WORKSPACE": "~/override-ws",
        "KYMEM_RECALL_SOCKET": str(tmp_path / "override.sock"),
        "KYMEM_RECALL_DAEMON_BIN": str(tmp_path / "override-bin"),
    }
    cfg = load_config(env=env, home_dir=fake_home)

    assert cfg.sources["config_path"] == "env"
    assert cfg.sources["home"] == "file"
    assert cfg.sources["workspace_dir"] == "env"
    assert cfg.workspace_dir == fake_home / "override-ws"
    assert cfg.sources["recall_socket"] == "env"
    assert cfg.recall_socket == tmp_path / "override.sock"
    assert cfg.sources["recall_daemon_bin"] == "env"
    assert cfg.recall_daemon_bin == tmp_path / "override-bin"


def test_missing_explicit_or_env_config_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.toml"
    with pytest.raises(ConfigError):
        load_config(missing, env={}, home_dir=tmp_path)

    with pytest.raises(ConfigError):
        load_config(env={"KYMEM_CONFIG": str(missing)}, home_dir=tmp_path)


def test_invalid_toml_and_bad_field_types_raise(tmp_path: Path) -> None:
    malformed = tmp_path / "bad.toml"
    malformed.write_text("[paths\nhome = 123\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(malformed, env={}, home_dir=tmp_path)

    bad_section = tmp_path / "bad_section.toml"
    bad_section.write_text('paths = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_section, env={}, home_dir=tmp_path)


def test_extended_subsystem_sections_and_env_overrides(tmp_path: Path) -> None:
    fake_home = tmp_path / "userhome"
    cfg_file = tmp_path / "extended.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                'home = "data"',
                'workspace = "ws"',
                "",
                "[projects]",
                'meta_project_slug = "meta"',
                'aliases = { app = ["AppRepo", "app-wt"] }',
                "",
                "[recall]",
                "top_k = 5",
                "refresh_interval_turns = 10",
                'extra_skip_prefixes = ["BOT:"]',
                'paired_entries = [["C-a", "C-b"]]',
                "",
                "[rules]",
                'clients = ["codex", "gemini"]',
                "",
                "[sync]",
                'publisher_repo = "pub"',
                'expected_remotes = ["https://example.com/repo.git"]',
                "audit_max_age_seconds = 7200",
                "",
                "[handoff]",
                "max_lines = 32",
                'link_scheme = "custom-thread://"',
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(
        cfg_file,
        env={"KYMEM_RECALL_TOP_K": "4", "KYMEM_SYNC_AUDIT_DIR": str(tmp_path / "audit")},
        home_dir=fake_home,
    )
    assert cfg.recall.top_k == 4
    assert cfg.recall.refresh_interval_turns == 10
    assert cfg.recall.extra_skip_prefixes == ("BOT:",)
    assert cfg.recall.project_mappings == (("AppRepo", "app"), ("app-wt", "app"))
    assert cfg.recall.meta_project_slug == "meta"
    assert cfg.recall.paired_entries == (("C-a", "C-b"),)
    assert cfg.rules.clients == ("codex", "gemini")
    assert cfg.sync.publisher_repo == (tmp_path / "data" / "pub")
    assert cfg.sync.audit_dir == tmp_path / "audit"
    assert cfg.sync.audit_max_age_seconds == 7200
    assert cfg.handoff.max_lines == 32
    assert cfg.handoff.link_scheme == "custom-thread://"
    assert cfg.resolved_daemon_bin().name == "daemon.mjs"

    bad_field = tmp_path / "bad_field.toml"
    bad_field.write_text("[paths]\nhome = 42\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_field, env={}, home_dir=tmp_path)

    empty_field = tmp_path / "empty_field.toml"
    empty_field.write_text('[recall]\nsocket = "   "\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(empty_field, env={}, home_dir=tmp_path)
