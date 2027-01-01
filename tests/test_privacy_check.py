from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "privacy_check.py"

_SPEC = importlib.util.spec_from_file_location("privacy_check", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
privacy_check = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = privacy_check
_SPEC.loader.exec_module(privacy_check)


def test_clean_directory_passes(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(
        "Use user" + "@" + "example.com or admin" + "@" + "example.org.\n"
        "Public DNS 8.8.8.8 and 172.32.0.1 and 100.63.0.1 are fine.\n",
        encoding="utf-8",
    )
    findings = privacy_check.scan_directory(tmp_path, env={})
    assert findings == []


def test_detects_abs_home_paths_emails_ips_secrets_and_extra_terms(tmp_path: Path) -> None:
    unix_path = "/" + "home" + "/alice/notes.md"
    win_path = "C:" + "\\Users\\" + "alice\\docs"
    private_email = "alice" + "@" + "corp.invalid"
    rfc1918 = ".".join(["192", "168", "1", "20"])
    cgnat = ".".join(["100", "100", "42", "7"])
    token_sk = "sk-" + ("x" * 24)
    token_ghp = "ghp_" + ("y" * 24)
    token_aws = "AKIA" + ("1" * 16)
    pem_line = "-----BEGIN " + "OPENSSH " + "PRIVATE KEY-----"

    sample = tmp_path / "leaks.txt"
    sample.write_text(
        "\n".join(
            [
                unix_path,
                win_path,
                private_email,
                rfc1918,
                cgnat,
                token_sk,
                token_ghp,
                token_aws,
                pem_line,
                "Contains CodenameAlpha reference",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    findings = privacy_check.scan_directory(
        tmp_path,
        env={"KYMEM_PRIVACY_EXTRA_TERMS": "codenamealpha,otherterm"},
    )
    rules_by_line = {(f.line, f.rule) for f in findings}

    assert (1, "abs_home_path") in rules_by_line
    assert (2, "abs_home_path") in rules_by_line
    assert (3, "email") in rules_by_line
    assert (4, "private_ip") in rules_by_line
    assert (5, "private_ip") in rules_by_line
    assert (6, "secret_token") in rules_by_line
    assert (7, "secret_token") in rules_by_line
    assert (8, "secret_token") in rules_by_line
    assert (9, "secret_token") in rules_by_line
    assert (10, "extra_term") in rules_by_line


def test_skips_git_directory_and_binary_files(tmp_path: Path) -> None:
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("alice" + "@" + "corp.invalid\n", encoding="utf-8")

    binary_file = tmp_path / "blob.bin"
    binary_file.write_bytes(b"\x00\x01" + ("alice" + "@" + "corp.invalid").encode("utf-8"))

    assert privacy_check.scan_directory(tmp_path, env={}) == []


def test_skips_worktree_git_pointer_file(tmp_path: Path) -> None:
    git_ptr = tmp_path / ".git"
    git_ptr.write_text("gitdir: /" + "home" + "/alice/repo/.git/worktrees/wt\n", encoding="utf-8")
    assert privacy_check.scan_directory(tmp_path, env={}) == []


def test_repository_itself_is_clean() -> None:
    exit_code = privacy_check.main(["--root", str(REPO_ROOT)])
    assert exit_code == 0
