"""Typed configuration loading and boundary validation for KyMem."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import re
import tomllib
from typing import Any, Literal

ConfigSource = Literal["cli", "env", "file", "default"]

_ENV_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


class ConfigError(ValueError):
    """Raised when KyMem configuration files or values are invalid."""


@dataclass(frozen=True, slots=True)
class KyMemConfig:
    """Resolved KyMem runtime paths and where each value came from."""

    home: Path
    config_path: Path
    config_exists: bool
    workspace_dir: Path
    hooks_dir: Path
    recall_socket: Path
    recall_index: Path
    recall_daemon_bin: Path | None
    sources: dict[str, ConfigSource]


def _expand_env_vars(raw: str, env: Mapping[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return env.get(name, match.group(0))

    return _ENV_VAR_RE.sub(_replace, raw)


def _expand_path(
    raw: str | Path,
    *,
    home_dir: Path,
    env: Mapping[str, str],
    base_dir: Path | None = None,
    field_name: str,
) -> Path:
    text = str(raw).strip()
    if not text:
        raise ConfigError(f"Configuration path '{field_name}' must not be empty.")

    expanded = _expand_env_vars(text, env)
    if expanded == "~":
        path = home_dir
    elif expanded.startswith("~/") or expanded.startswith("~\\"):
        path = home_dir / expanded[2:]
    else:
        path = Path(expanded)

    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path

    return Path(os.path.normpath(str(path)))


def _read_section(data: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in data:
        return {}
    section = data[name]
    if not isinstance(section, dict):
        raise ConfigError(f"Section '[{name}]' must be a TOML table.")
    return section


def _read_optional_str(section: dict[str, Any], key: str, section_name: str) -> str | None:
    if key not in section:
        return None
    value = section[key]
    if not isinstance(value, str):
        raise ConfigError(
            f"Field '{section_name}.{key}' must be a string, got {type(value).__name__}."
        )
    if not value.strip():
        raise ConfigError(f"Field '{section_name}.{key}' must not be empty.")
    return value


def _resolve_config_path(
    config_path: Path | str | None,
    *,
    env: Mapping[str, str],
    home_dir: Path,
) -> tuple[Path, ConfigSource, bool]:
    if config_path is not None:
        resolved = _expand_path(
            config_path,
            home_dir=home_dir,
            env=env,
            field_name="config_path",
        )
        if not resolved.exists():
            raise ConfigError(f"Config file not found: {resolved}")
        if resolved.is_dir():
            raise ConfigError(f"Config path is a directory, expected a file: {resolved}")
        return resolved, "cli", True

    env_config = env.get("KYMEM_CONFIG")
    if env_config is not None and env_config.strip():
        resolved = _expand_path(
            env_config,
            home_dir=home_dir,
            env=env,
            field_name="KYMEM_CONFIG",
        )
        if not resolved.exists():
            raise ConfigError(f"Config file from KYMEM_CONFIG not found: {resolved}")
        if resolved.is_dir():
            raise ConfigError(
                f"Config path from KYMEM_CONFIG is a directory, expected a file: {resolved}"
            )
        return resolved, "env", True

    xdg_config = env.get("XDG_CONFIG_HOME")
    if xdg_config is not None and xdg_config.strip():
        config_root = _expand_path(
            xdg_config,
            home_dir=home_dir,
            env=env,
            field_name="XDG_CONFIG_HOME",
        )
        resolved = config_root / "kymem" / "config.toml"
    else:
        resolved = home_dir / ".config" / "kymem" / "config.toml"

    if resolved.is_dir():
        raise ConfigError(f"Default config path is a directory, expected a file: {resolved}")
    return resolved, "default", resolved.is_file()


def _parse_toml_file(path: Path) -> dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Unable to read config file {path}: {exc}") from exc

    try:
        return tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc


def _resolve_path_setting(
    *,
    env_key: str,
    file_value: str | None,
    default_path: Path,
    env: Mapping[str, str],
    home_dir: Path,
    file_base_dir: Path,
    field_name: str,
) -> tuple[Path, ConfigSource]:
    env_value = env.get(env_key)
    if env_value is not None and env_value.strip():
        return (
            _expand_path(
                env_value,
                home_dir=home_dir,
                env=env,
                field_name=env_key,
            ),
            "env",
        )
    if file_value is not None:
        return (
            _expand_path(
                file_value,
                home_dir=home_dir,
                env=env,
                base_dir=file_base_dir,
                field_name=field_name,
            ),
            "file",
        )
    return Path(os.path.normpath(str(default_path))), "default"


def load_config(
    config_path: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> KyMemConfig:
    """Load KyMem configuration with CLI > env > TOML file > default precedence."""
    env_map: Mapping[str, str] = os.environ if env is None else env
    resolved_home_dir = Path.home() if home_dir is None else Path(home_dir)

    resolved_config_path, config_source, config_exists = _resolve_config_path(
        config_path,
        env=env_map,
        home_dir=resolved_home_dir,
    )

    raw_data = _parse_toml_file(resolved_config_path) if config_exists else {}
    paths_section = _read_section(raw_data, "paths")
    recall_section = _read_section(raw_data, "recall")

    file_home = _read_optional_str(paths_section, "home", "paths")
    file_workspace = _read_optional_str(paths_section, "workspace", "paths")
    file_hooks = _read_optional_str(paths_section, "hooks", "paths")
    file_socket = _read_optional_str(recall_section, "socket", "recall")
    file_index = _read_optional_str(recall_section, "index", "recall")
    file_daemon_bin = _read_optional_str(recall_section, "daemon_bin", "recall")

    xdg_data = env_map.get("XDG_DATA_HOME")
    if xdg_data is not None and xdg_data.strip():
        default_home = (
            _expand_path(
                xdg_data,
                home_dir=resolved_home_dir,
                env=env_map,
                field_name="XDG_DATA_HOME",
            )
            / "kymem"
        )
    else:
        default_home = resolved_home_dir / ".local" / "share" / "kymem"

    home, home_source = _resolve_path_setting(
        env_key="KYMEM_HOME",
        file_value=file_home,
        default_path=default_home,
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=resolved_config_path.parent,
        field_name="paths.home",
    )
    workspace_dir, workspace_source = _resolve_path_setting(
        env_key="KYMEM_WORKSPACE",
        file_value=file_workspace,
        default_path=home / "workspace",
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="paths.workspace",
    )
    hooks_dir, hooks_source = _resolve_path_setting(
        env_key="KYMEM_HOOKS_DIR",
        file_value=file_hooks,
        default_path=home / "hooks",
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="paths.hooks",
    )
    recall_socket, socket_source = _resolve_path_setting(
        env_key="KYMEM_RECALL_SOCKET",
        file_value=file_socket,
        default_path=home / "recall" / "bge.sock",
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="recall.socket",
    )
    recall_index, index_source = _resolve_path_setting(
        env_key="KYMEM_RECALL_INDEX",
        file_value=file_index,
        default_path=home / "recall" / "index.bin",
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="recall.index",
    )

    env_daemon_bin = env_map.get("KYMEM_RECALL_DAEMON_BIN")
    if env_daemon_bin is not None and env_daemon_bin.strip():
        recall_daemon_bin: Path | None = _expand_path(
            env_daemon_bin,
            home_dir=resolved_home_dir,
            env=env_map,
            field_name="KYMEM_RECALL_DAEMON_BIN",
        )
        daemon_bin_source: ConfigSource = "env"
    elif file_daemon_bin is not None:
        recall_daemon_bin = _expand_path(
            file_daemon_bin,
            home_dir=resolved_home_dir,
            env=env_map,
            base_dir=home,
            field_name="recall.daemon_bin",
        )
        daemon_bin_source = "file"
    else:
        recall_daemon_bin = None
        daemon_bin_source = "default"

    sources: dict[str, ConfigSource] = {
        "config_path": config_source,
        "home": home_source,
        "workspace_dir": workspace_source,
        "hooks_dir": hooks_source,
        "recall_socket": socket_source,
        "recall_index": index_source,
        "recall_daemon_bin": daemon_bin_source,
    }

    return KyMemConfig(
        home=home,
        config_path=resolved_config_path,
        config_exists=config_exists,
        workspace_dir=workspace_dir,
        hooks_dir=hooks_dir,
        recall_socket=recall_socket,
        recall_index=recall_index,
        recall_daemon_bin=recall_daemon_bin,
        sources=sources,
    )
