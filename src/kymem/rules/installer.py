"""Config-driven, preflight-validated client rules distribution for KyMem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from kymem.config import RulesConfig


@dataclass(frozen=True, slots=True)
class RulesInstallReport:
    """Result summary emitted by ``install_rules``."""

    dry_run: bool
    changed: tuple[str, ...]
    managed_files: int
    symlinks: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["changed"] = list(self.changed)
        return data


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _check_no_symlink_parents(path: Path, stop_at: Path) -> None:
    current = path.parent
    resolved_stop = stop_at.resolve(strict=False)
    while True:
        if current == stop_at or current == resolved_stop:
            break
        if current.is_symlink():
            raise ValueError(f"Refusing to traverse symlinked parent directory: {current}")
        if current == current.parent:
            break
        current = current.parent


def _resolve_entry_file(cfg: RulesConfig) -> tuple[str, Path]:
    for name in cfg.entry_files:
        candidate = cfg.source_dir / name
        if candidate.is_file():
            return name, candidate
    searched = ", ".join(cfg.entry_files)
    raise ValueError(f"No rules entry file found in {cfg.source_dir} (checked: {searched})")


def _load_previous_state(state_file: Path) -> dict[str, str]:
    if not state_file.is_file():
        return {}
    raw = json.loads(state_file.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        hashes = raw.get("hashes") if isinstance(raw.get("hashes"), dict) else raw
        return {
            str(k): str(v)
            for k, v in hashes.items()
            if isinstance(k, str) and isinstance(v, str)
        }
    return {}


def _render_windows_entry(
    entry_text: str,
    entry_path: Path,
    cfg: RulesConfig,
) -> str:
    marker = cfg.windows_header_marker or (
        f"Canonical local rules: `{entry_path}` and its\n`{cfg.guides_dir}/` directory."
    )
    if marker not in entry_text:
        raise ValueError(
            f"Windows rendering requires header marker in {entry_path}: {marker!r}"
        )
    win_source = cfg.windows_source_uri or str(cfg.source_dir)
    replacement = (
        f"Canonical local rules: `{win_source}/{entry_path.name}` and its\n"
        f"`{cfg.guides_dir}/` directory."
    )
    rendered = entry_text.replace(marker, replacement, 1)
    win_home = cfg.windows_native_home or str(cfg.windows_home)
    rendered = rendered.replace(
        "Resolve guide paths against the canonical directory",
        f"Resolve guide paths against `{win_home}/.agent-rules/{cfg.guides_dir}`",
    )
    suffix = "\nPaths in the guides refer to the host environment; run host-local operations there.\n"
    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered + suffix


def install_rules(cfg: RulesConfig, *, dry_run: bool = False) -> RulesInstallReport:
    """Render and distribute canonical agent rules to configured client targets."""
    entry_name, entry_path = _resolve_entry_file(cfg)
    entry_text = entry_path.read_text(encoding="utf-8")

    override_path = cfg.source_dir / cfg.gemini_override_file
    override_text = (
        override_path.read_text(encoding="utf-8").strip()
        if override_path.is_file()
        else ""
    )

    guides_content: dict[str, bytes] = {}
    guides_root = cfg.source_dir / cfg.guides_dir
    for guide_name in cfg.guides:
        guide_file = guides_root / guide_name
        if guide_file.is_file():
            guides_content[guide_name] = guide_file.read_bytes()

    managed_files: list[tuple[Path, bytes, Path]] = []
    symlinks: list[tuple[Path, Path, Path]] = []

    clients = set(cfg.clients)
    local_home = cfg.local_home

    if "cursor" in clients:
        cursor_body = (
            "---\n"
            "description: Shared Agent instructions\n"
            "alwaysApply: true\n"
            "---\n\n"
            + entry_text
        ).encode("utf-8")
        managed_files.append(
            (local_home / ".cursor" / "rules" / "00-shared-kb.mdc", cursor_body, local_home)
        )

    if "codex" in clients:
        symlinks.append((local_home / ".codex" / "AGENTS.md", entry_path, local_home))

    if "workspace_entry" in clients:
        symlinks.append((local_home / "AGENTS.md", entry_path, local_home))

    if "gemini" in clients:
        gemini_target = local_home / ".gemini" / "GEMINI.md"
        if override_text:
            gemini_body = (entry_text.rstrip() + "\n\n" + override_text + "\n").encode("utf-8")
            managed_files.append((gemini_target, gemini_body, local_home))
        else:
            symlinks.append((gemini_target, entry_path, local_home))

    if "claude" in clients:
        claude_target = local_home / ".claude" / "CLAUDE.md"
        include_line = f"@{entry_path}"
        if claude_target.exists() or claude_target.is_symlink():
            if claude_target.is_symlink():
                raise ValueError(f"Refusing to manage symlinked file: {claude_target}")
            existing_claude = claude_target.read_text(encoding="utf-8")
            if include_line not in existing_claude:
                raise ValueError(
                    f"Existing {claude_target} does not reference {include_line}; refusing overwrite."
                )
        else:
            claude_body = f"# Global instructions\n\n{include_line}\n".encode("utf-8")
            managed_files.append((claude_target, claude_body, local_home))

    if cfg.windows_home is not None:
        win_home = cfg.windows_home
        win_entry_text = _render_windows_entry(entry_text, entry_path, cfg)
        win_entry_bytes = win_entry_text.encode("utf-8")
        for guide_name, guide_bytes in guides_content.items():
            managed_files.append(
                (win_home / ".agent-rules" / cfg.guides_dir / guide_name, guide_bytes, win_home)
            )
        managed_files.append((win_home / ".agent-rules" / entry_name, win_entry_bytes, win_home))
        win_cursor = (
            "---\n"
            "description: Shared Agent instructions\n"
            "alwaysApply: true\n"
            "---\n\n"
            + win_entry_text
        ).encode("utf-8")
        managed_files.append(
            (win_home / ".cursor" / "rules" / "00-shared-kb.mdc", win_cursor, win_home)
        )
        win_gemini = (
            (win_entry_text.rstrip() + "\n\n" + override_text + "\n").encode("utf-8")
            if override_text
            else win_entry_bytes
        )
        managed_files.append((win_home / ".gemini" / "GEMINI.md", win_gemini, win_home))

    # Order writes so guide files are exposed before entrypoint files.
    entry_names = {entry_name, "GEMINI.md", "KB_USAGE.md", "AGENTS.md"}
    ordered_files = sorted(
        managed_files,
        key=lambda item: (
            1 if (item[0].name in entry_names or item[0].suffix == ".mdc") else 0,
            str(item[0]),
        ),
    )

    lock_path = Path(f"{cfg.state_file}.lock")
    lock_fd: int | None = None
    try:
        if not dry_run:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)

        previous = _load_previous_state(cfg.state_file)
        changed: list[str] = []
        new_hashes: dict[str, str] = dict(previous)

        # Preflight all managed files before mutating anything.
        for target, desired_bytes, stop_root in ordered_files:
            _check_no_symlink_parents(target, stop_root)
            if target.is_symlink():
                raise ValueError(f"Managed file target is a symlink: {target}")
            desired_hash = _sha256_bytes(desired_bytes)
            if target.exists():
                current_bytes = target.read_bytes()
                current_hash = _sha256_bytes(current_bytes)
                if current_hash != desired_hash:
                    prev_hash = previous.get(str(target))
                    if prev_hash is not None and current_hash != prev_hash:
                        raise ValueError(
                            f"Refusing to overwrite manually modified file: {target}"
                        )
                    if prev_hash is None:
                        raise ValueError(
                            f"Refusing to overwrite untracked existing file: {target}"
                        )
                    changed.append(str(target))
            else:
                changed.append(str(target))
            new_hashes[str(target)] = desired_hash

        # Preflight all symlinks.
        for link_path, link_target, stop_root in symlinks:
            _check_no_symlink_parents(link_path, stop_root)
            if link_path.is_symlink():
                existing_dest = Path(os.readlink(link_path))
                if existing_dest != link_target:
                    raise ValueError(
                        f"Symlink {link_path} points to {existing_dest}, expected {link_target}"
                    )
            elif link_path.exists():
                raise ValueError(f"Refusing to replace non-symlink file with symlink: {link_path}")
            else:
                changed.append(str(link_path))

        if not dry_run:
            for target, desired_bytes, _stop_root in ordered_files:
                if str(target) in changed:
                    _atomic_write_bytes(target, desired_bytes)
            for link_path, link_target, _stop_root in symlinks:
                if str(link_path) in changed:
                    link_path.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(link_target, link_path)

            state_payload = json.dumps({"hashes": new_hashes}, indent=2, sort_keys=True) + "\n"
            _atomic_write_bytes(cfg.state_file, state_payload.encode("utf-8"), mode=0o600)

        return RulesInstallReport(
            dry_run=dry_run,
            changed=tuple(changed),
            managed_files=len(ordered_files),
            symlinks=len(symlinks),
        )
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass
