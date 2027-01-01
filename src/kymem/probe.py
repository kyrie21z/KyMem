"""Read-only status and doctor probes for KyMem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import socket
import stat
import sys
from typing import Any, Literal

from kymem import __version__
from kymem.config import KyMemConfig

RecallDaemonState = Literal["running", "socket_stale", "stopped", "not_configured"]
CheckSeverity = Literal["pass", "warn", "fail"]

_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_SOCKET_TIMEOUT_SECONDS = 0.2
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[po]_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN " r"(?:RSA |EC |OPENSSH )?" r"PRIVATE KEY-----"),
    ),
)


@dataclass(frozen=True, slots=True)
class WorkspaceStatus:
    """Read-only summary of the configured Markdown workspace."""

    path: str
    exists: bool
    markdown_files: int
    total_files: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class RecallStatus:
    """Read-only summary of the local recall daemon socket and index."""

    socket_path: str
    daemon_state: RecallDaemonState
    daemon_bin: str | None
    daemon_bin_exists: bool
    index_path: str
    index_exists: bool
    index_bytes: int


@dataclass(frozen=True, slots=True)
class StatusReport:
    """Complete read-only status snapshot for KyMem."""

    version: str
    config_path: str
    config_exists: bool
    home: str
    workspace: WorkspaceStatus
    recall: RecallStatus
    hooks_dir: str
    hooks_dir_exists: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    """Single diagnostic check emitted by ``kymem doctor``."""

    name: str
    status: CheckSeverity
    message: str
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """Aggregated diagnostic report for ``kymem doctor``."""

    checks: tuple[DoctorCheck, ...]

    @property
    def ok(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [asdict(check) for check in self.checks],
        }


def _scan_workspace(workspace_dir: Path) -> WorkspaceStatus:
    if not workspace_dir.is_dir():
        return WorkspaceStatus(
            path=str(workspace_dir),
            exists=False,
            markdown_files=0,
            total_files=0,
            total_bytes=0,
        )

    markdown_files = 0
    total_files = 0
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(workspace_dir, followlinks=False):
        dirnames[:] = [name for name in dirnames if name != ".git"]
        base = Path(dirpath)
        for filename in filenames:
            entry = base / filename
            try:
                st = entry.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            total_files += 1
            total_bytes += st.st_size
            if entry.suffix.lower() in _MARKDOWN_SUFFIXES:
                markdown_files += 1

    return WorkspaceStatus(
        path=str(workspace_dir),
        exists=True,
        markdown_files=markdown_files,
        total_files=total_files,
        total_bytes=total_bytes,
    )


def _probe_recall_socket(socket_path: Path) -> RecallDaemonState:
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return "stopped"
    except OSError:
        return "socket_stale"

    if not stat.S_ISSOCK(st.st_mode):
        return "socket_stale"

    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        return "not_configured"

    try:
        with socket.socket(af_unix, socket.SOCK_STREAM) as client:
            client.settimeout(_SOCKET_TIMEOUT_SECONDS)
            client.connect(str(socket_path))
        return "running"
    except OSError:
        return "socket_stale"


def _probe_recall(config: KyMemConfig) -> RecallStatus:
    daemon_state = _probe_recall_socket(config.recall_socket)
    daemon_bin_str = str(config.recall_daemon_bin) if config.recall_daemon_bin else None
    daemon_bin_exists = bool(
        config.recall_daemon_bin is not None and config.recall_daemon_bin.is_file()
    )

    index_exists = False
    index_bytes = 0
    try:
        index_stat = config.recall_index.stat()
        if stat.S_ISREG(index_stat.st_mode):
            index_exists = True
            index_bytes = index_stat.st_size
    except OSError:
        pass

    return RecallStatus(
        socket_path=str(config.recall_socket),
        daemon_state=daemon_state,
        daemon_bin=daemon_bin_str,
        daemon_bin_exists=daemon_bin_exists,
        index_path=str(config.recall_index),
        index_exists=index_exists,
        index_bytes=index_bytes,
    )


def collect_status(config: KyMemConfig) -> StatusReport:
    """Collect a strictly read-only status snapshot from the local environment."""
    return StatusReport(
        version=__version__,
        config_path=str(config.config_path),
        config_exists=config.config_exists,
        home=str(config.home),
        workspace=_scan_workspace(config.workspace_dir),
        recall=_probe_recall(config),
        hooks_dir=str(config.hooks_dir),
        hooks_dir_exists=config.hooks_dir.is_dir(),
    )


def _check_directory(name: str, path: Path, missing_hint: str) -> DoctorCheck:
    if path.is_dir():
        return DoctorCheck(name=name, status="pass", message=f"Directory ready: {path}")
    if path.exists() or path.is_symlink():
        return DoctorCheck(
            name=name,
            status="fail",
            message=f"Path exists but is not a directory: {path}",
            hint=f"Point {name} to a directory or remove the conflicting file.",
        )
    return DoctorCheck(
        name=name,
        status="warn",
        message=f"Directory does not exist yet: {path}",
        hint=missing_hint,
    )


def _find_secret_matches(config_path: Path) -> list[str]:
    try:
        content = config_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    found: list[str] = []
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(content):
            found.append(label)
    return found


def _default_package_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) > 2 and (here.parents[2] / "pyproject.toml").is_file():
        return here.parents[2]
    return here.parent


def _check_privacy_boundary(
    config: KyMemConfig,
    *,
    package_root: Path | None,
) -> DoctorCheck:
    issues: list[str] = []

    if config.config_exists:
        secret_hits = _find_secret_matches(config.config_path)
        if secret_hits:
            issues.append(
                f"Secret-like pattern(s) detected in config file ({', '.join(secret_hits)})."
            )

    root_dir = (
        package_root if package_root is not None else _default_package_root()
    ).resolve(strict=False)
    ws_resolved = config.workspace_dir.resolve(strict=False)
    if ws_resolved == root_dir or ws_resolved.is_relative_to(root_dir):
        issues.append(
            f"Workspace directory ({ws_resolved}) is inside the KyMem source tree ({root_dir})."
        )

    if issues:
        return DoctorCheck(
            name="privacy_boundary",
            status="fail",
            message=" ".join(issues),
            hint="Move private workspace outside the KyMem repo and remove secrets from config.",
        )

    return DoctorCheck(
        name="privacy_boundary",
        status="pass",
        message="Workspace is outside the KyMem source tree and config has no detected secrets.",
    )


def run_doctor(
    config: KyMemConfig,
    *,
    package_root: Path | None = None,
) -> DoctorReport:
    """Run read-only diagnostic checks against the resolved KyMem configuration."""
    py_ver = sys.version_info
    if (py_ver.major, py_ver.minor) >= (3, 11):
        python_check = DoctorCheck(
            name="python_version",
            status="pass",
            message=f"Python {py_ver.major}.{py_ver.minor}.{py_ver.micro} satisfies >=3.11.",
        )
    else:
        python_check = DoctorCheck(
            name="python_version",
            status="fail",
            message=f"Python {py_ver.major}.{py_ver.minor}.{py_ver.micro} is below 3.11.",
            hint="Upgrade to Python 3.11 or newer.",
        )

    if config.config_exists:
        config_check = DoctorCheck(
            name="config_file",
            status="pass",
            message=f"Loaded config file: {config.config_path}",
        )
    else:
        config_check = DoctorCheck(
            name="config_file",
            status="warn",
            message=f"Config file not found; using defaults ({config.config_path}).",
            hint="Create a TOML config file or set KYMEM_HOME / KYMEM_CONFIG to customize paths.",
        )

    workspace_check = _check_directory(
        "workspace_dir",
        config.workspace_dir,
        "Create the workspace directory or set KYMEM_WORKSPACE to an existing Markdown tree.",
    )
    hooks_check = _check_directory(
        "hooks_dir",
        config.hooks_dir,
        "Create the hooks directory when enabling client lifecycle adapters.",
    )

    recall_status = _probe_recall(config)
    if recall_status.daemon_state == "running" and recall_status.index_exists:
        recall_check = DoctorCheck(
            name="recall_runtime",
            status="pass",
            message=(
                f"Recall daemon running at {recall_status.socket_path} "
                f"with index ({recall_status.index_bytes} bytes)."
            ),
        )
    else:
        recall_check = DoctorCheck(
            name="recall_runtime",
            status="warn",
            message=(
                f"Recall runtime not fully active "
                f"(daemon={recall_status.daemon_state}, index_exists={recall_status.index_exists})."
            ),
            hint="Phase 1 local BGE recall daemon and index are optional in Phase 0.",
        )

    privacy_check = _check_privacy_boundary(config, package_root=package_root)

    return DoctorReport(
        checks=(
            python_check,
            config_check,
            workspace_check,
            hooks_check,
            recall_check,
            privacy_check,
        )
    )
