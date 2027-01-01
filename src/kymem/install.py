"""Client hook shim installer for KyMem (thin forwarders with backup and dry-run support)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal

from kymem.config import KyMemConfig
from kymem.recall import bundled_daemon_path

ClientTarget = Literal["antigravity", "codex", "all"]
SHIM_MARKER = "# kymem-managed-shim"
JS_SHIM_MARKER = "// kymem-managed-shim"


@dataclass(frozen=True, slots=True)
class InstallAction:
    """Single planned or applied shim installation action."""

    client: str
    path: str
    action: Literal["create", "update", "unchanged"]
    target: str
    backup_path: str | None = None


@dataclass(frozen=True, slots=True)
class InstallReport:
    """Aggregated outcome of ``install_client_hooks``."""

    dry_run: bool
    client: str
    actions: tuple[InstallAction, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "client": self.client,
            "actions": [asdict(item) for item in self.actions],
        }


def _render_python_recall_shim(package_src_dir: Path, config_path: Path | None) -> str:
    src_literal = repr(str(package_src_dir))
    cfg_literal = repr(str(config_path)) if config_path is not None else "None"
    return (
        "#!/usr/bin/env python3\n"
        f"{SHIM_MARKER}: recall-hook\n"
        '"""Thin forwarding shim to KyMem recall hook engine."""\n\n'
        "from __future__ import annotations\n\n"
        "import os\n"
        "import sys\n\n"
        f"_FALLBACK_SRC = {src_literal}\n"
        f"_DEFAULT_CONFIG = {cfg_literal}\n\n"
        "if _DEFAULT_CONFIG and not os.environ.get('KYMEM_CONFIG') and os.path.isfile(_DEFAULT_CONFIG):\n"
        "    os.environ['KYMEM_CONFIG'] = _DEFAULT_CONFIG\n\n"
        "try:\n"
        "    try:\n"
        "        from kymem.recall.hook import run_hook_stdin\n"
        "    except ImportError:\n"
        "        if _FALLBACK_SRC and os.path.isdir(_FALLBACK_SRC) and _FALLBACK_SRC not in sys.path:\n"
        "            sys.path.insert(0, _FALLBACK_SRC)\n"
        "        from kymem.recall.hook import run_hook_stdin\n"
        "    raise SystemExit(run_hook_stdin())\n"
        "except Exception:\n"
        "    sys.stdout.write('{}\\n')\n"
        "    sys.stdout.flush()\n"
        "    raise SystemExit(0)\n"
    )


def _render_daemon_shim(daemon_path: Path) -> str:
    target_literal = repr(str(daemon_path))
    return (
        "#!/usr/bin/env node\n"
        f"{JS_SHIM_MARKER}: recall-daemon\n"
        'import { pathToFileURL } from "node:url";\n\n'
        f"const TARGET = {target_literal};\n"
        "await import(pathToFileURL(TARGET).href);\n"
    )


def _atomic_write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o755)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _is_managed_shim(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:512]
    except OSError:
        return False
    return SHIM_MARKER in head or JS_SHIM_MARKER in head


def _apply_shim(
    *,
    client: str,
    dest: Path,
    content: str,
    target_desc: str,
    backup_dir: Path,
    timestamp: str,
    dry_run: bool,
) -> InstallAction:
    exists = dest.exists() or dest.is_symlink()
    if dest.is_file() and not dest.is_symlink():
        try:
            current = dest.read_text(encoding="utf-8")
        except OSError:
            current = ""
        if current == content:
            return InstallAction(
                client=client,
                path=str(dest),
                action="unchanged",
                target=target_desc,
                backup_path=None,
            )

    backup_str: str | None = None
    if exists and not _is_managed_shim(dest):
        backup_dest = backup_dir / f"{dest.name}.bak.{timestamp}"
        backup_str = str(backup_dest)
        if not dry_run:
            backup_dir.mkdir(parents=True, exist_ok=True)
            if dest.is_symlink():
                target_val = os.readlink(dest)
                backup_dest.write_text(f"symlink -> {target_val}\n", encoding="utf-8")
            else:
                shutil.copy2(dest, backup_dest)

    if not dry_run:
        if dest.is_symlink():
            dest.unlink()
        _atomic_write_executable(dest, content)

    return InstallAction(
        client=client,
        path=str(dest),
        action="update" if exists else "create",
        target=target_desc,
        backup_path=backup_str,
    )


def install_client_hooks(
    config: KyMemConfig,
    *,
    client: ClientTarget = "antigravity",
    target_dir: Path | None = None,
    backup_dir: Path | None = None,
    compat_aliases: tuple[str, ...] = (),
    dry_run: bool = False,
    home_dir: Path | None = None,
) -> InstallReport:
    """Install ultra-thin forwarding shims into client hook directories."""
    resolved_home = Path.home() if home_dir is None else Path(home_dir)
    package_src_dir = Path(__file__).resolve().parent.parent
    daemon_target = config.resolved_daemon_bin()
    if not daemon_target.is_file() or _is_managed_shim(daemon_target):
        daemon_target = bundled_daemon_path()

    cfg_path = config.config_path if config.config_exists else None
    py_shim = _render_python_recall_shim(package_src_dir, cfg_path)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    clients = ("antigravity", "codex") if client == "all" else (client,)
    actions: list[InstallAction] = []

    for item_client in clients:
        if item_client == "antigravity":
            dest_dir = (
                target_dir
                if target_dir is not None
                else (
                    config.hooks_dir
                    if config.sources.get("hooks_dir") in {"env", "file"}
                    else resolved_home / ".gemini" / "config" / "hooks"
                )
            )
            bk_dir = backup_dir if backup_dir is not None else dest_dir / ".kymem-backups"

            actions.append(
                _apply_shim(
                    client="antigravity",
                    dest=dest_dir / "kymem_recall_hook.py",
                    content=py_shim,
                    target_desc="kymem.recall.hook:run_hook_stdin",
                    backup_dir=bk_dir,
                    timestamp=timestamp,
                    dry_run=dry_run,
                )
            )

            for alias_name in compat_aliases:
                clean_name = Path(alias_name).name
                if not clean_name or clean_name == "kymem_recall_hook.py":
                    continue
                actions.append(
                    _apply_shim(
                        client="antigravity",
                        dest=dest_dir / clean_name,
                        content=py_shim,
                        target_desc="kymem.recall.hook:run_hook_stdin",
                        backup_dir=bk_dir,
                        timestamp=timestamp,
                        dry_run=dry_run,
                    )
                )

            daemon_dest = dest_dir / "bge_recall_daemon.mjs"
            effective_daemon = (
                bundled_daemon_path()
                if daemon_target.resolve(strict=False) == daemon_dest.resolve(strict=False)
                else daemon_target
            )
            actions.append(
                _apply_shim(
                    client="antigravity",
                    dest=daemon_dest,
                    content=_render_daemon_shim(effective_daemon),
                    target_desc=str(effective_daemon),
                    backup_dir=bk_dir,
                    timestamp=timestamp,
                    dry_run=dry_run,
                )
            )
        elif item_client == "codex":
            dest_dir = (
                target_dir if target_dir is not None else resolved_home / ".codex" / "hooks"
            )
            bk_dir = backup_dir if backup_dir is not None else dest_dir / ".kymem-backups"
            actions.append(
                _apply_shim(
                    client="codex",
                    dest=dest_dir / "kymem_recall_hook.py",
                    content=py_shim,
                    target_desc="kymem.recall.hook:run_hook_stdin",
                    backup_dir=bk_dir,
                    timestamp=timestamp,
                    dry_run=dry_run,
                )
            )

    return InstallReport(
        dry_run=dry_run,
        client=client,
        actions=tuple(actions),
    )
