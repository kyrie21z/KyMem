from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile

import pytest

from kymem import __version__
from kymem.cli import main
from kymem.config import load_config
from kymem.probe import collect_status


def test_collect_status_is_strictly_read_only(tmp_path: Path) -> None:
    fake_home = tmp_path / "isolated"
    cfg = load_config(env={}, home_dir=fake_home)

    report = collect_status(cfg)

    assert not fake_home.exists()
    assert report.version == __version__
    assert report.config_exists is False
    assert report.workspace.exists is False
    assert report.workspace.markdown_files == 0
    assert report.workspace.total_files == 0
    assert report.workspace.total_bytes == 0
    assert report.recall.daemon_state == "stopped"
    assert report.recall.index_exists is False
    assert report.hooks_dir_exists is False


def test_collect_status_counts_workspace_and_skips_git_and_broken_symlinks(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    (ws / "notes").mkdir(parents=True)
    (ws / ".git").mkdir(parents=True)

    md_one = ws / "README.md"
    md_two = ws / "notes" / "lesson.MARKDOWN"
    txt_file = ws / "notes" / "data.txt"
    git_md = ws / ".git" / "ignored.md"

    md_one.write_text("# Root\n", encoding="utf-8")
    md_two.write_text("## Lesson\n", encoding="utf-8")
    txt_file.write_text("plain", encoding="utf-8")
    git_md.write_text("should be skipped", encoding="utf-8")

    broken_link = ws / "broken.md"
    broken_link.symlink_to(ws / "missing-target.md")

    hooks = tmp_path / "hooks"
    hooks.mkdir()
    index_file = tmp_path / "index.bin"
    index_file.write_bytes(b"12345678")
    daemon_bin = tmp_path / "bge-daemon"
    daemon_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    cfg = load_config(
        env={
            "KYMEM_HOME": str(tmp_path),
            "KYMEM_WORKSPACE": str(ws),
            "KYMEM_HOOKS_DIR": str(hooks),
            "KYMEM_RECALL_INDEX": str(index_file),
            "KYMEM_RECALL_DAEMON_BIN": str(daemon_bin),
        },
        home_dir=tmp_path,
    )

    report = collect_status(cfg)
    expected_bytes = (
        md_one.stat().st_size + md_two.stat().st_size + txt_file.stat().st_size
    )

    assert report.workspace.exists is True
    assert report.workspace.markdown_files == 2
    assert report.workspace.total_files == 3
    assert report.workspace.total_bytes == expected_bytes
    assert report.hooks_dir_exists is True
    assert report.recall.index_exists is True
    assert report.recall.index_bytes == 8
    assert report.recall.daemon_bin_exists is True


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not supported on platform")
def test_collect_status_probes_real_unix_socket_running_and_stale(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="kymem-", dir="/tmp") as short_dir:
        sock_path = Path(short_dir) / "bge.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(1)

        cfg = load_config(
            env={"KYMEM_HOME": str(tmp_path), "KYMEM_RECALL_SOCKET": str(sock_path)},
            home_dir=tmp_path,
        )
        try:
            running_report = collect_status(cfg)
            assert running_report.recall.daemon_state == "running"
        finally:
            server.close()

        stale_report = collect_status(cfg)
        assert stale_report.recall.daemon_state == "socket_stale"


def test_collect_status_marks_regular_file_at_socket_path_stale(tmp_path: Path) -> None:
    fake_sock = tmp_path / "not-a-socket.sock"
    fake_sock.write_text("stale", encoding="utf-8")
    cfg = load_config(
        env={"KYMEM_HOME": str(tmp_path), "KYMEM_RECALL_SOCKET": str(fake_sock)},
        home_dir=tmp_path,
    )

    report = collect_status(cfg)
    assert report.recall.daemon_state == "socket_stale"


def test_cli_status_json_version_and_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KYMEM_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("KYMEM_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    code = main(["status", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == __version__
    assert payload["home"] == str(tmp_path / "data")
    assert payload["recall"]["daemon_state"] == "stopped"

    err_code = main(["--config", str(tmp_path / "missing.toml"), "status", "--json"])
    assert err_code == 2
    err_payload = json.loads(capsys.readouterr().err)
    assert "error" in err_payload

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"kymem {__version__}"
