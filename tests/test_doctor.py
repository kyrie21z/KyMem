from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile

import pytest

from kymem.cli import main
from kymem.config import load_config
from kymem.probe import run_doctor


def _checks_by_name(report):
    return {check.name: check for check in report.checks}


def test_doctor_defaults_ok_with_warnings(tmp_path: Path) -> None:
    fake_home = tmp_path / "user-home"
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()

    cfg = load_config(env={}, home_dir=fake_home)
    report = run_doctor(cfg, package_root=fake_repo)
    checks = _checks_by_name(report)

    assert report.ok is True
    assert checks["python_version"].status == "pass"
    assert checks["config_file"].status == "warn"
    assert checks["workspace_dir"].status == "warn"
    assert checks["hooks_dir"].status == "warn"
    assert checks["recall_runtime"].status == "warn"
    assert checks["privacy_boundary"].status == "pass"


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not supported on platform")
def test_doctor_all_pass_when_runtime_ready(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    ws = tmp_path / "workspace"
    ws.mkdir()
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    index_file = tmp_path / "index.bin"
    index_file.write_bytes(b"idx")

    with tempfile.TemporaryDirectory(prefix="kymem-doc-", dir="/tmp") as short_dir:
        sock_path = Path(short_dir) / "bge.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(1)

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            "\n".join(
                [
                    "[paths]",
                    f'home = "{tmp_path.as_posix()}"',
                    f'workspace = "{ws.as_posix()}"',
                    f'hooks = "{hooks.as_posix()}"',
                    "",
                    "[recall]",
                    f'socket = "{sock_path.as_posix()}"',
                    f'index = "{index_file.as_posix()}"',
                ]
            ),
            encoding="utf-8",
        )
        cfg = load_config(cfg_file, env={}, home_dir=tmp_path)
        try:
            report = run_doctor(cfg, package_root=fake_repo)
        finally:
            server.close()

    checks = _checks_by_name(report)
    assert report.ok is True
    assert all(check.status == "pass" for check in checks.values())


def test_doctor_fails_when_workspace_or_hooks_is_a_file(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    not_a_dir_ws = tmp_path / "ws-file"
    not_a_dir_ws.write_text("file", encoding="utf-8")
    not_a_dir_hooks = tmp_path / "hooks-file"
    not_a_dir_hooks.write_text("file", encoding="utf-8")

    cfg = load_config(
        env={
            "KYMEM_HOME": str(tmp_path),
            "KYMEM_WORKSPACE": str(not_a_dir_ws),
            "KYMEM_HOOKS_DIR": str(not_a_dir_hooks),
        },
        home_dir=tmp_path,
    )
    report = run_doctor(cfg, package_root=fake_repo)
    checks = _checks_by_name(report)

    assert report.ok is False
    assert checks["workspace_dir"].status == "fail"
    assert checks["hooks_dir"].status == "fail"


def test_doctor_privacy_boundary_catches_workspace_inside_repo(tmp_path: Path) -> None:
    fake_repo = tmp_path / "kymem-repo"
    nested_ws = fake_repo / "private-notes"
    nested_ws.mkdir(parents=True)

    cfg = load_config(
        env={"KYMEM_HOME": str(tmp_path), "KYMEM_WORKSPACE": str(nested_ws)},
        home_dir=tmp_path,
    )
    report = run_doctor(cfg, package_root=fake_repo)
    checks = _checks_by_name(report)

    assert report.ok is False
    assert checks["privacy_boundary"].status == "fail"


def test_doctor_privacy_boundary_catches_secret_in_config(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()

    synthetic_secret = "sk-" + ("A" * 24)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'# token = "{synthetic_secret}"\n[paths]\nworkspace = "{ws.as_posix()}"\n',
        encoding="utf-8",
    )

    cfg = load_config(cfg_file, env={}, home_dir=tmp_path)
    report = run_doctor(cfg, package_root=fake_repo)
    checks = _checks_by_name(report)

    assert report.ok is False
    assert checks["privacy_boundary"].status == "fail"


def test_cli_doctor_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KYMEM_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("KYMEM_CONFIG", raising=False)
    monkeypatch.delenv("KYMEM_WORKSPACE", raising=False)
    monkeypatch.delenv("KYMEM_HOOKS_DIR", raising=False)

    ok_code = main(["doctor", "--json"])
    assert ok_code == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["ok"] is True

    bad_ws = tmp_path / "not-a-dir"
    bad_ws.write_text("oops", encoding="utf-8")
    monkeypatch.setenv("KYMEM_WORKSPACE", str(bad_ws))

    fail_code = main(["doctor", "--json"])
    assert fail_code == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["ok"] is False
