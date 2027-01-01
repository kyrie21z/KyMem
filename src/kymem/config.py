"""Typed configuration loading and boundary validation for KyMem."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import tomllib
from typing import Any, Literal

ConfigSource = Literal["cli", "env", "file", "default"]

_ENV_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")

DEFAULT_RULE_ENTRY_FILES: tuple[str, ...] = ("AGENTS.md", "KB_USAGE.md")
DEFAULT_RULE_GUIDES: tuple[str, ...] = (
    "kb-query.md",
    "kb-import.md",
    "shared-experience.md",
    "lessons.md",
    "research-evidence.md",
    "working-practices.md",
)
DEFAULT_RULE_CLIENTS: tuple[str, ...] = (
    "cursor",
    "codex",
    "workspace_entry",
    "gemini",
    "claude",
)


class ConfigError(ValueError):
    """Raised when KyMem configuration files or values are invalid."""


@dataclass(frozen=True, slots=True)
class RecallConfig:
    """Configuration for local hybrid recall and lifecycle hooks."""

    enabled: bool
    cache_root: Path
    hf_cache_dir: Path
    runtime_dir: Path
    node_bin: Path | None
    hot_timeout_s: float
    cold_timeout_s: float
    top_k: int
    refresh_interval_turns: int
    state_max_age_s: int
    recite_every_n: int
    state_dir: Path
    log_path: Path
    user_profile_path: Path
    projects_dir: Path
    lessons_dir: Path
    references_dir: Path
    triggers_path: Path
    context_state_active_dir: Path
    transcript_roots: tuple[Path, ...]
    project_mappings: tuple[tuple[str, str], ...] = ()
    meta_project_slug: str | None = None
    extra_skip_prefixes: tuple[str, ...] = ()
    exact_id_dirs: dict[str, Path] = field(default_factory=dict)
    paired_entries: tuple[tuple[str, ...], ...] = ()
    live_state_guards: dict[str, dict[str, str]] = field(default_factory=dict)
    signal_keywords: dict[str, tuple[str, ...]] = field(default_factory=dict)
    model_id: str = "Xenova/bge-small-zh-v1.5"
    model_dim: int = 512
    query_prefix: str = ""
    snippet_label: str = ""
    idle_ttl_ms: int = 300_000
    stat_check_interval_ms: int = 1_500
    rrf_k: int = 60
    rrf_weight_vector: float = 1.0
    rrf_weight_lexical: float = 0.85
    rrf_weight_signature: float = 1.6
    rrf_min_score: float = 0.012
    vector_solo_min_score: float = 0.60
    mmr_lambda: float = 0.7
    mmr_dup_threshold: float = 0.85
    max_snippet_chars: int = 350
    lifecycle_stats_path: Path = field(default_factory=lambda: Path("lifecycle_stats.json"))
    stale_after_days: int = 45
    stale_decay: float = 0.65


@dataclass(frozen=True, slots=True)
class RulesConfig:
    """Configuration for client rules rendering and distribution."""

    source_dir: Path
    local_home: Path
    state_file: Path
    entry_files: tuple[str, ...] = DEFAULT_RULE_ENTRY_FILES
    gemini_override_file: str = "GEMINI.overrides.md"
    guides_dir: str = "agent-guides"
    guides: tuple[str, ...] = DEFAULT_RULE_GUIDES
    clients: tuple[str, ...] = DEFAULT_RULE_CLIENTS
    windows_home: Path | None = None
    windows_native_home: str | None = None
    windows_source_uri: str | None = None
    windows_header_marker: str | None = None


@dataclass(frozen=True, slots=True)
class SyncConfig:
    """Configuration for peer Markdown sync and local freshness diagnostics."""

    publisher_repo: Path | None
    lessons_dir: Path
    usage_file: Path
    audit_dir: Path
    expected_remotes: tuple[str, ...] = ()
    github_repo: str = ""
    require_private_remote: bool = True
    branch: str = "main"
    noreply_suffix: str = "@users.noreply.github.com"
    remote_stale_after_seconds: int = 3600
    audit_max_age_seconds: int = 86400
    systemd_unit: str = ""
    project_root: Path | None = None
    registry_pointer: str = "registry/current"
    records_dir: str = "docs/research/records"
    handoff_glob: str = ".ai-bridge/*/agent-status.md"


@dataclass(frozen=True, slots=True)
class HandoffConfig:
    """Configuration for atomic handoff publication and dream-state tracking."""

    registry_file: Path
    state_file: Path
    run_lock: Path
    io_lock: Path
    max_lines: int = 40
    link_scheme: str = "t3-thread://"


@dataclass(frozen=True, slots=True)
class KyMemConfig:
    """Resolved KyMem runtime paths and subsystem configuration."""

    home: Path
    config_path: Path
    config_exists: bool
    workspace_dir: Path
    hooks_dir: Path
    recall_socket: Path
    recall_index: Path
    recall_daemon_bin: Path | None
    sources: dict[str, ConfigSource]
    recall: RecallConfig
    rules: RulesConfig
    sync: SyncConfig
    handoff: HandoffConfig

    def resolved_daemon_bin(self) -> Path:
        """Return configured daemon path or fall back to the bundled daemon.mjs."""
        if self.recall_daemon_bin is not None:
            return self.recall_daemon_bin
        return Path(__file__).resolve().parent / "recall" / "daemon.mjs"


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


def _read_optional_str(
    section: dict[str, Any],
    key: str,
    section_name: str,
    *,
    allow_empty: bool = False,
) -> str | None:
    if key not in section:
        return None
    value = section[key]
    if not isinstance(value, str):
        raise ConfigError(
            f"Field '{section_name}.{key}' must be a string, got {type(value).__name__}."
        )
    if not allow_empty and not value.strip():
        raise ConfigError(f"Field '{section_name}.{key}' must not be empty.")
    return value


def _read_optional_bool(section: dict[str, Any], key: str, section_name: str) -> bool | None:
    if key not in section:
        return None
    value = section[key]
    if not isinstance(value, bool):
        raise ConfigError(
            f"Field '{section_name}.{key}' must be a boolean, got {type(value).__name__}."
        )
    return value


def _read_optional_int(
    section: dict[str, Any],
    key: str,
    section_name: str,
    *,
    minimum: int | None = None,
) -> int | None:
    if key not in section:
        return None
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"Field '{section_name}.{key}' must be an integer, got {type(value).__name__}."
        )
    if minimum is not None and value < minimum:
        raise ConfigError(f"Field '{section_name}.{key}' must be >= {minimum}.")
    return value


def _read_optional_float(
    section: dict[str, Any],
    key: str,
    section_name: str,
    *,
    minimum: float | None = None,
) -> float | None:
    if key not in section:
        return None
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"Field '{section_name}.{key}' must be a number, got {type(value).__name__}."
        )
    result = float(value)
    if minimum is not None and result < minimum:
        raise ConfigError(f"Field '{section_name}.{key}' must be >= {minimum}.")
    return result


def _read_str_list(
    section: dict[str, Any],
    key: str,
    section_name: str,
    default: tuple[str, ...] = (),
) -> tuple[str, ...]:
    if key not in section:
        return default
    raw = section[key]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError(f"Field '{section_name}.{key}' must be an array of strings.")
    return tuple(item.strip() for item in raw if item.strip())


def _parse_bool_env(env: Mapping[str, str], keys: tuple[str, ...], default: bool) -> bool:
    for key in keys:
        raw = env.get(key)
        if raw is not None and raw.strip():
            lowered = raw.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
            raise ConfigError(f"Invalid boolean in {key}: {raw!r}")
    return default


def _parse_int_env(
    env: Mapping[str, str],
    keys: tuple[str, ...],
    default: int,
    *,
    minimum: int | None = None,
) -> int:
    for key in keys:
        raw = env.get(key)
        if raw is not None and raw.strip():
            try:
                value = int(raw.strip())
            except ValueError as exc:
                raise ConfigError(f"Invalid integer in {key}: {raw!r}") from exc
            if minimum is not None and value < minimum:
                raise ConfigError(f"Environment variable {key} must be >= {minimum}.")
            return value
    return default


def _parse_float_env(
    env: Mapping[str, str],
    keys: tuple[str, ...],
    default: float,
    *,
    minimum: float | None = None,
) -> float:
    for key in keys:
        raw = env.get(key)
        if raw is not None and raw.strip():
            try:
                value = float(raw.strip())
            except ValueError as exc:
                raise ConfigError(f"Invalid number in {key}: {raw!r}") from exc
            if minimum is not None and value < minimum:
                raise ConfigError(f"Environment variable {key} must be >= {minimum}.")
            return value
    return default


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
    env_key: str | tuple[str, ...],
    file_value: str | None,
    default_path: Path,
    env: Mapping[str, str],
    home_dir: Path,
    file_base_dir: Path,
    field_name: str,
) -> tuple[Path, ConfigSource]:
    env_keys = (env_key,) if isinstance(env_key, str) else env_key
    for key in env_keys:
        env_value = env.get(key)
        if env_value is not None and env_value.strip():
            return (
                _expand_path(
                    env_value,
                    home_dir=home_dir,
                    env=env,
                    field_name=key,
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


def _resolve_optional_path(
    *,
    env_keys: tuple[str, ...],
    file_value: str | None,
    env: Mapping[str, str],
    home_dir: Path,
    file_base_dir: Path,
    field_name: str,
) -> tuple[Path | None, ConfigSource]:
    for key in env_keys:
        env_value = env.get(key)
        if env_value is not None and env_value.strip():
            return (
                _expand_path(
                    env_value,
                    home_dir=home_dir,
                    env=env,
                    field_name=key,
                ),
                "env",
            )
    if file_value is not None and file_value.strip():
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
    return None, "default"


def _parse_project_mappings(raw_data: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    projects_section = _read_section(raw_data, "projects")
    mappings: list[tuple[str, str]] = []

    raw_mappings = projects_section.get("mappings")
    if raw_mappings is not None:
        if not isinstance(raw_mappings, list):
            raise ConfigError("Field 'projects.mappings' must be an array of tables.")
        for idx, item in enumerate(raw_mappings):
            if not isinstance(item, dict):
                raise ConfigError(f"Field 'projects.mappings[{idx}]' must be a table.")
            marker = _read_optional_str(item, "marker", f"projects.mappings[{idx}]")
            slug = _read_optional_str(item, "slug", f"projects.mappings[{idx}]")
            if marker is None or slug is None:
                raise ConfigError(
                    f"Field 'projects.mappings[{idx}]' requires non-empty 'marker' and 'slug'."
                )
            mappings.append((marker.strip(), slug.strip()))

    raw_aliases = projects_section.get("aliases")
    if raw_aliases is not None:
        if not isinstance(raw_aliases, dict):
            raise ConfigError("Field 'projects.aliases' must be a table mapping slug to markers.")
        for slug, markers in raw_aliases.items():
            if not isinstance(slug, str) or not slug.strip():
                raise ConfigError("Keys in 'projects.aliases' must be non-empty strings.")
            if isinstance(markers, str):
                marker_list = [markers]
            elif isinstance(markers, list) and all(isinstance(m, str) for m in markers):
                marker_list = markers
            else:
                raise ConfigError(
                    f"Field 'projects.aliases.{slug}' must be a string or array of strings."
                )
            for marker in marker_list:
                if marker.strip():
                    mappings.append((marker.strip(), slug.strip()))

    return tuple(mappings)


def _parse_recall_config(
    raw_data: dict[str, Any],
    *,
    home: Path,
    workspace_dir: Path,
    env: Mapping[str, str],
    home_dir: Path,
) -> RecallConfig:
    recall_section = _read_section(raw_data, "recall")
    projects_section = _read_section(raw_data, "projects")

    xdg_cache = env.get("XDG_CACHE_HOME")
    if xdg_cache is not None and xdg_cache.strip():
        default_cache_root = (
            _expand_path(
                xdg_cache,
                home_dir=home_dir,
                env=env,
                field_name="XDG_CACHE_HOME",
            )
            / "kymem"
            / "recall"
        )
    else:
        default_cache_root = home_dir / ".cache" / "kymem" / "recall"

    cache_root, _ = _resolve_path_setting(
        env_key=("KYMEM_RECALL_CACHE_ROOT", "BGE_RECALL_CACHE_ROOT"),
        file_value=_read_optional_str(recall_section, "cache_root", "recall"),
        default_path=default_cache_root,
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="recall.cache_root",
    )
    hf_cache_dir, _ = _resolve_path_setting(
        env_key=("KYMEM_RECALL_HF_CACHE", "BGE_RECALL_HF_CACHE"),
        file_value=_read_optional_str(recall_section, "hf_cache_dir", "recall"),
        default_path=cache_root / "hf-cache",
        env=env,
        home_dir=home_dir,
        file_base_dir=cache_root,
        field_name="recall.hf_cache_dir",
    )
    runtime_dir, _ = _resolve_path_setting(
        env_key=("KYMEM_RECALL_RUNTIME_DIR", "BGE_RECALL_RUNTIME_DIR"),
        file_value=_read_optional_str(recall_section, "runtime_dir", "recall"),
        default_path=cache_root / "runtime",
        env=env,
        home_dir=home_dir,
        file_base_dir=cache_root,
        field_name="recall.runtime_dir",
    )
    node_bin, _ = _resolve_optional_path(
        env_keys=("KYMEM_RECALL_NODE_BIN", "BGE_RECALL_NODE_BIN"),
        file_value=_read_optional_str(recall_section, "node_bin", "recall"),
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="recall.node_bin",
    )
    state_dir, _ = _resolve_path_setting(
        env_key="KYMEM_STATE_DIR",
        file_value=_read_optional_str(recall_section, "state_dir", "recall"),
        default_path=home / "state",
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="recall.state_dir",
    )
    log_path, _ = _resolve_path_setting(
        env_key="KYMEM_RECALL_LOG_PATH",
        file_value=_read_optional_str(recall_section, "log_path", "recall"),
        default_path=home / "logs" / "recall.log",
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="recall.log_path",
    )
    user_profile_path, _ = _resolve_path_setting(
        env_key="KYMEM_USER_PROFILE",
        file_value=_read_optional_str(recall_section, "user_profile", "recall"),
        default_path=workspace_dir / "user-profile.md",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="recall.user_profile",
    )
    projects_dir, _ = _resolve_path_setting(
        env_key="KYMEM_PROJECTS_DIR",
        file_value=_read_optional_str(recall_section, "projects_dir", "recall"),
        default_path=workspace_dir / "projects",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="recall.projects_dir",
    )
    lessons_dir, _ = _resolve_path_setting(
        env_key="KYMEM_LESSONS_DIR",
        file_value=_read_optional_str(recall_section, "lessons_dir", "recall"),
        default_path=workspace_dir / "lessons",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="recall.lessons_dir",
    )
    references_dir, _ = _resolve_path_setting(
        env_key="KYMEM_REFERENCES_DIR",
        file_value=_read_optional_str(recall_section, "references_dir", "recall"),
        default_path=workspace_dir / "references",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="recall.references_dir",
    )
    triggers_path, _ = _resolve_path_setting(
        env_key=("KYMEM_RECALL_TRIGGERS_PATH", "BGE_RECALL_TRIGGERS_PATH"),
        file_value=_read_optional_str(recall_section, "triggers_path", "recall"),
        default_path=references_dir / "recall-triggers.json",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="recall.triggers_path",
    )
    context_state_active_dir, _ = _resolve_path_setting(
        env_key="KYMEM_CONTEXT_STATE_DIR",
        file_value=_read_optional_str(recall_section, "context_state_active_dir", "recall"),
        default_path=workspace_dir / "context-state" / "active",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="recall.context_state_active_dir",
    )

    raw_transcript_roots = _read_str_list(
        recall_section,
        "transcript_roots",
        "recall",
        default=(),
    )
    if raw_transcript_roots:
        transcript_roots = tuple(
            _expand_path(
                item,
                home_dir=home_dir,
                env=env,
                base_dir=home,
                field_name="recall.transcript_roots",
            )
            for item in raw_transcript_roots
        )
    else:
        transcript_roots = (home_dir / ".gemini" / "antigravity-cli" / "brain",)

    raw_exact_dirs = recall_section.get("exact_id_dirs")
    exact_id_dirs: dict[str, Path] = {}
    if raw_exact_dirs is not None:
        if not isinstance(raw_exact_dirs, dict):
            raise ConfigError("Field 'recall.exact_id_dirs' must be a table.")
        for prefix, raw_path in raw_exact_dirs.items():
            if not isinstance(prefix, str) or not isinstance(raw_path, str):
                raise ConfigError("Entries in 'recall.exact_id_dirs' must map string to path.")
            exact_id_dirs[prefix.strip().upper()] = _expand_path(
                raw_path,
                home_dir=home_dir,
                env=env,
                base_dir=workspace_dir,
                field_name=f"recall.exact_id_dirs.{prefix}",
            )

    raw_paired = recall_section.get("paired_entries")
    paired_entries: list[tuple[str, ...]] = []
    if raw_paired is not None:
        if not isinstance(raw_paired, list):
            raise ConfigError("Field 'recall.paired_entries' must be an array of string arrays.")
        for idx, group in enumerate(raw_paired):
            if not isinstance(group, list) or not all(isinstance(x, str) for x in group):
                raise ConfigError(
                    f"Field 'recall.paired_entries[{idx}]' must be an array of strings."
                )
            cleaned = tuple(x.strip() for x in group if x.strip())
            if len(cleaned) >= 2:
                paired_entries.append(cleaned)

    raw_guards = recall_section.get("live_state_guards")
    live_state_guards: dict[str, dict[str, str]] = {}
    if raw_guards is not None:
        if not isinstance(raw_guards, dict):
            raise ConfigError("Field 'recall.live_state_guards' must be a table.")
        for slug, guard in raw_guards.items():
            if not isinstance(slug, str) or not isinstance(guard, dict):
                raise ConfigError(f"Field 'recall.live_state_guards.{slug}' must be a table.")
            title = _read_optional_str(guard, "title", f"recall.live_state_guards.{slug}")
            target = _read_optional_str(guard, "target", f"recall.live_state_guards.{slug}")
            if title is None or target is None:
                raise ConfigError(
                    f"Field 'recall.live_state_guards.{slug}' requires 'title' and 'target'."
                )
            live_state_guards[slug.strip()] = {"title": title, "target": target}

    raw_signals = recall_section.get("signal_keywords")
    signal_keywords: dict[str, tuple[str, ...]] = {}
    if raw_signals is not None:
        if not isinstance(raw_signals, dict):
            raise ConfigError("Field 'recall.signal_keywords' must be a table.")
        for scope, terms in raw_signals.items():
            if not isinstance(scope, str) or not isinstance(terms, list) or not all(
                isinstance(t, str) for t in terms
            ):
                raise ConfigError(
                    f"Field 'recall.signal_keywords.{scope}' must be an array of strings."
                )
            signal_keywords[scope.strip()] = tuple(t.strip() for t in terms if t.strip())

    file_enabled = _read_optional_bool(recall_section, "enabled", "recall")
    enabled = _parse_bool_env(
        env,
        ("KYMEM_RECALL_ENABLED", "BGE_RECALL_ENABLED"),
        True if file_enabled is None else file_enabled,
    )
    file_hot = _read_optional_float(recall_section, "hot_timeout_s", "recall", minimum=0.01)
    hot_timeout_s = _parse_float_env(
        env,
        ("KYMEM_RECALL_HOT_TIMEOUT_S", "BGE_RECALL_HOT_TIMEOUT_S"),
        0.25 if file_hot is None else file_hot,
        minimum=0.01,
    )
    file_cold = _read_optional_float(recall_section, "cold_timeout_s", "recall", minimum=0.05)
    cold_timeout_s = _parse_float_env(
        env,
        ("KYMEM_RECALL_COLD_TIMEOUT_S", "BGE_RECALL_COLD_TIMEOUT_S"),
        1.2 if file_cold is None else file_cold,
        minimum=0.05,
    )
    file_top_k = _read_optional_int(recall_section, "top_k", "recall", minimum=1)
    top_k = _parse_int_env(
        env,
        ("KYMEM_RECALL_TOP_K", "BGE_RECALL_TOP_K"),
        3 if file_top_k is None else file_top_k,
        minimum=1,
    )
    file_refresh = _read_optional_int(recall_section, "refresh_interval_turns", "recall", minimum=1)
    refresh_interval_turns = _parse_int_env(
        env,
        ("KYMEM_REFRESH_INTERVAL_TURNS", "AGY_KB_REFRESH_INTERVAL_TURNS"),
        8 if file_refresh is None else file_refresh,
        minimum=1,
    )
    file_state_age = _read_optional_int(recall_section, "state_max_age_s", "recall", minimum=1)
    state_max_age_s = _parse_int_env(
        env,
        ("KYMEM_STATE_MAX_AGE_S", "AGY_KB_STATE_MAX_AGE_S"),
        86400 if file_state_age is None else file_state_age,
        minimum=1,
    )
    file_recite = _read_optional_int(recall_section, "recite_every_n", "recall", minimum=1)
    recite_every_n = _parse_int_env(
        env,
        ("KYMEM_RECITE_EVERY_N", "AGY_KB_RECITE_EVERY_N"),
        8 if file_recite is None else file_recite,
        minimum=1,
    )
    file_idle_ttl = _read_optional_int(recall_section, "idle_ttl_ms", "recall", minimum=500)
    idle_ttl_ms = _parse_int_env(
        env,
        ("KYMEM_RECALL_IDLE_TTL_MS", "BGE_RECALL_IDLE_TTL_MS"),
        300_000 if file_idle_ttl is None else file_idle_ttl,
        minimum=500,
    )
    file_stat_interval = _read_optional_int(
        recall_section, "stat_check_interval_ms", "recall", minimum=50
    )
    stat_check_interval_ms = _parse_int_env(
        env,
        ("KYMEM_RECALL_STAT_CHECK_INTERVAL_MS", "BGE_RECALL_STAT_CHECK_INTERVAL_MS"),
        1_500 if file_stat_interval is None else file_stat_interval,
        minimum=50,
    )

    model_id = (
        env.get("KYMEM_RECALL_MODEL_ID")
        or _read_optional_str(recall_section, "model_id", "recall")
        or "Xenova/bge-small-zh-v1.5"
    )
    file_model_dim = _read_optional_int(recall_section, "model_dim", "recall", minimum=1)
    model_dim = _parse_int_env(
        env,
        ("KYMEM_RECALL_MODEL_DIM",),
        512 if file_model_dim is None else file_model_dim,
        minimum=1,
    )
    query_prefix = env.get("KYMEM_RECALL_QUERY_PREFIX")
    if query_prefix is None:
        query_prefix = _read_optional_str(
            recall_section, "query_prefix", "recall", allow_empty=True
        ) or ""
    snippet_label = env.get("KYMEM_RECALL_SNIPPET_LABEL")
    if snippet_label is None:
        snippet_label = _read_optional_str(
            recall_section, "snippet_label", "recall", allow_empty=True
        ) or ""

    meta_project_slug = _read_optional_str(
        projects_section, "meta_project_slug", "projects", allow_empty=True
    ) or None
    extra_skip_prefixes = _read_str_list(recall_section, "extra_skip_prefixes", "recall")

    file_rrf_k = _read_optional_int(recall_section, "rrf_k", "recall", minimum=1)
    rrf_k = _parse_int_env(
        env,
        ("KYMEM_RECALL_RRF_K",),
        60 if file_rrf_k is None else file_rrf_k,
        minimum=1,
    )
    file_w_vec = _read_optional_float(recall_section, "rrf_weight_vector", "recall", minimum=0.0)
    rrf_weight_vector = _parse_float_env(
        env,
        ("KYMEM_RECALL_RRF_WEIGHT_VECTOR",),
        1.0 if file_w_vec is None else file_w_vec,
        minimum=0.0,
    )
    file_w_lex = _read_optional_float(recall_section, "rrf_weight_lexical", "recall", minimum=0.0)
    rrf_weight_lexical = _parse_float_env(
        env,
        ("KYMEM_RECALL_RRF_WEIGHT_LEXICAL",),
        0.85 if file_w_lex is None else file_w_lex,
        minimum=0.0,
    )
    file_w_sig = _read_optional_float(
        recall_section, "rrf_weight_signature", "recall", minimum=0.0
    )
    rrf_weight_signature = _parse_float_env(
        env,
        ("KYMEM_RECALL_RRF_WEIGHT_SIGNATURE",),
        1.6 if file_w_sig is None else file_w_sig,
        minimum=0.0,
    )
    file_rrf_min = _read_optional_float(recall_section, "rrf_min_score", "recall", minimum=0.0)
    rrf_min_score = _parse_float_env(
        env,
        ("KYMEM_RECALL_RRF_MIN_SCORE",),
        0.012 if file_rrf_min is None else file_rrf_min,
        minimum=0.0,
    )
    file_vec_solo = _read_optional_float(
        recall_section, "vector_solo_min_score", "recall", minimum=0.0
    )
    vector_solo_min_score = _parse_float_env(
        env,
        ("KYMEM_RECALL_VECTOR_SOLO_MIN_SCORE",),
        0.60 if file_vec_solo is None else file_vec_solo,
        minimum=0.0,
    )
    if vector_solo_min_score > 1.0:
        raise ConfigError("recall.vector_solo_min_score must be <= 1.0")
    file_mmr_lambda = _read_optional_float(recall_section, "mmr_lambda", "recall", minimum=0.0)
    mmr_lambda = _parse_float_env(
        env,
        ("KYMEM_RECALL_MMR_LAMBDA",),
        0.7 if file_mmr_lambda is None else file_mmr_lambda,
        minimum=0.0,
    )
    if mmr_lambda > 1.0:
        raise ConfigError("recall.mmr_lambda must be <= 1.0")

    file_mmr_dup = _read_optional_float(recall_section, "mmr_dup_threshold", "recall", minimum=0.0)
    mmr_dup_threshold = _parse_float_env(
        env,
        ("KYMEM_RECALL_MMR_DUP_THRESHOLD",),
        0.85 if file_mmr_dup is None else file_mmr_dup,
        minimum=0.0,
    )
    if mmr_dup_threshold > 1.0:
        raise ConfigError("recall.mmr_dup_threshold must be <= 1.0")

    file_max_snippet = _read_optional_int(
        recall_section, "max_snippet_chars", "recall", minimum=40
    )
    max_snippet_chars = _parse_int_env(
        env,
        ("KYMEM_RECALL_MAX_SNIPPET_CHARS",),
        350 if file_max_snippet is None else file_max_snippet,
        minimum=40,
    )

    lifecycle_stats_path, _ = _resolve_path_setting(
        env_key="KYMEM_LIFECYCLE_STATS_PATH",
        file_value=_read_optional_str(recall_section, "lifecycle_stats_path", "recall"),
        default_path=state_dir / "lifecycle_stats.json",
        env=env,
        home_dir=home_dir,
        file_base_dir=state_dir,
        field_name="recall.lifecycle_stats_path",
    )

    file_stale_days = _read_optional_int(
        recall_section, "stale_after_days", "recall", minimum=1
    )
    stale_after_days = _parse_int_env(
        env,
        ("KYMEM_RECALL_STALE_DAYS",),
        45 if file_stale_days is None else file_stale_days,
        minimum=1,
    )

    file_stale_decay = _read_optional_float(
        recall_section, "stale_decay", "recall", minimum=0.0
    )
    stale_decay = _parse_float_env(
        env,
        ("KYMEM_RECALL_STALE_DECAY",),
        0.65 if file_stale_decay is None else file_stale_decay,
        minimum=0.0,
    )
    if stale_decay <= 0.0 or stale_decay > 1.0:
        raise ConfigError("recall.stale_decay must be in (0.0, 1.0]")

    return RecallConfig(
        enabled=enabled,
        cache_root=cache_root,
        hf_cache_dir=hf_cache_dir,
        runtime_dir=runtime_dir,
        node_bin=node_bin,
        hot_timeout_s=hot_timeout_s,
        cold_timeout_s=cold_timeout_s,
        top_k=top_k,
        refresh_interval_turns=refresh_interval_turns,
        state_max_age_s=state_max_age_s,
        recite_every_n=recite_every_n,
        state_dir=state_dir,
        log_path=log_path,
        user_profile_path=user_profile_path,
        projects_dir=projects_dir,
        lessons_dir=lessons_dir,
        references_dir=references_dir,
        triggers_path=triggers_path,
        context_state_active_dir=context_state_active_dir,
        transcript_roots=transcript_roots,
        project_mappings=_parse_project_mappings(raw_data),
        meta_project_slug=meta_project_slug,
        extra_skip_prefixes=extra_skip_prefixes,
        exact_id_dirs=exact_id_dirs,
        paired_entries=tuple(paired_entries),
        live_state_guards=live_state_guards,
        signal_keywords=signal_keywords,
        model_id=model_id,
        model_dim=model_dim,
        query_prefix=query_prefix,
        snippet_label=snippet_label,
        idle_ttl_ms=idle_ttl_ms,
        stat_check_interval_ms=stat_check_interval_ms,
        rrf_k=rrf_k,
        rrf_weight_vector=rrf_weight_vector,
        rrf_weight_lexical=rrf_weight_lexical,
        rrf_weight_signature=rrf_weight_signature,
        rrf_min_score=rrf_min_score,
        vector_solo_min_score=vector_solo_min_score,
        mmr_lambda=mmr_lambda,
        mmr_dup_threshold=mmr_dup_threshold,
        max_snippet_chars=max_snippet_chars,
        lifecycle_stats_path=lifecycle_stats_path,
        stale_after_days=stale_after_days,
        stale_decay=stale_decay,
    )


def _parse_rules_config(
    raw_data: dict[str, Any],
    *,
    home: Path,
    workspace_dir: Path,
    env: Mapping[str, str],
    home_dir: Path,
) -> RulesConfig:
    section = _read_section(raw_data, "rules")
    source_dir, _ = _resolve_path_setting(
        env_key="KYMEM_RULES_SOURCE",
        file_value=_read_optional_str(section, "source", "rules"),
        default_path=workspace_dir,
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="rules.source",
    )
    local_home, _ = _resolve_path_setting(
        env_key="KYMEM_RULES_LOCAL_HOME",
        file_value=_read_optional_str(section, "local_home", "rules"),
        default_path=home_dir,
        env=env,
        home_dir=home_dir,
        file_base_dir=home_dir,
        field_name="rules.local_home",
    )
    state_file, _ = _resolve_path_setting(
        env_key="KYMEM_RULES_STATE",
        file_value=_read_optional_str(section, "state_file", "rules"),
        default_path=home / "rules" / "client-rules-state.json",
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="rules.state_file",
    )
    windows_home, _ = _resolve_optional_path(
        env_keys=("KYMEM_RULES_WINDOWS_HOME",),
        file_value=_read_optional_str(section, "windows_home", "rules", allow_empty=True),
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="rules.windows_home",
    )

    return RulesConfig(
        source_dir=source_dir,
        local_home=local_home,
        state_file=state_file,
        entry_files=_read_str_list(section, "entry_files", "rules", DEFAULT_RULE_ENTRY_FILES),
        gemini_override_file=_read_optional_str(section, "gemini_override_file", "rules")
        or "GEMINI.overrides.md",
        guides_dir=_read_optional_str(section, "guides_dir", "rules") or "agent-guides",
        guides=_read_str_list(section, "guides", "rules", DEFAULT_RULE_GUIDES),
        clients=_read_str_list(section, "clients", "rules", DEFAULT_RULE_CLIENTS),
        windows_home=windows_home,
        windows_native_home=_read_optional_str(
            section, "windows_native_home", "rules", allow_empty=True
        )
        or None,
        windows_source_uri=_read_optional_str(
            section, "windows_source_uri", "rules", allow_empty=True
        )
        or None,
        windows_header_marker=_read_optional_str(
            section, "windows_header_marker", "rules", allow_empty=True
        )
        or None,
    )


def _parse_sync_config(
    raw_data: dict[str, Any],
    *,
    home: Path,
    workspace_dir: Path,
    env: Mapping[str, str],
    home_dir: Path,
) -> SyncConfig:
    section = _read_section(raw_data, "sync")
    publisher_repo, _ = _resolve_optional_path(
        env_keys=("KYMEM_SYNC_REPO",),
        file_value=_read_optional_str(section, "publisher_repo", "sync", allow_empty=True),
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="sync.publisher_repo",
    )
    lessons_dir, _ = _resolve_path_setting(
        env_key="KYMEM_SYNC_LESSONS_DIR",
        file_value=_read_optional_str(section, "lessons_dir", "sync"),
        default_path=workspace_dir / "lessons",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="sync.lessons_dir",
    )
    usage_file, _ = _resolve_path_setting(
        env_key="KYMEM_SYNC_USAGE_FILE",
        file_value=_read_optional_str(section, "usage_file", "sync"),
        default_path=workspace_dir / "KB_USAGE.md",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="sync.usage_file",
    )
    audit_dir, _ = _resolve_path_setting(
        env_key="KYMEM_SYNC_AUDIT_DIR",
        file_value=_read_optional_str(section, "audit_dir", "sync"),
        default_path=home / "sync" / "audit",
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="sync.audit_dir",
    )
    project_root, _ = _resolve_optional_path(
        env_keys=("KYMEM_PROJECT_ROOT",),
        file_value=_read_optional_str(section, "project_root", "sync", allow_empty=True),
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="sync.project_root",
    )
    req_priv = _read_optional_bool(section, "require_private_remote", "sync")
    stale_remote = _read_optional_int(
        section, "remote_stale_after_seconds", "sync", minimum=60
    )
    audit_max_age = _read_optional_int(section, "audit_max_age_seconds", "sync", minimum=60)

    return SyncConfig(
        publisher_repo=publisher_repo,
        lessons_dir=lessons_dir,
        usage_file=usage_file,
        audit_dir=audit_dir,
        expected_remotes=_read_str_list(section, "expected_remotes", "sync"),
        github_repo=_read_optional_str(section, "github_repo", "sync", allow_empty=True) or "",
        require_private_remote=True if req_priv is None else req_priv,
        branch=_read_optional_str(section, "branch", "sync") or "main",
        noreply_suffix=_read_optional_str(section, "noreply_suffix", "sync")
        or "@users.noreply.github.com",
        remote_stale_after_seconds=3600 if stale_remote is None else stale_remote,
        audit_max_age_seconds=86400 if audit_max_age is None else audit_max_age,
        systemd_unit=_read_optional_str(section, "systemd_unit", "sync", allow_empty=True) or "",
        project_root=project_root,
        registry_pointer=_read_optional_str(section, "registry_pointer", "sync")
        or "registry/current",
        records_dir=_read_optional_str(section, "records_dir", "sync") or "docs/research/records",
        handoff_glob=_read_optional_str(section, "handoff_glob", "sync")
        or ".ai-bridge/*/agent-status.md",
    )


def _parse_handoff_config(
    raw_data: dict[str, Any],
    *,
    home: Path,
    workspace_dir: Path,
    env: Mapping[str, str],
    home_dir: Path,
) -> HandoffConfig:
    section = _read_section(raw_data, "handoff")
    registry_file, _ = _resolve_path_setting(
        env_key="KYMEM_HANDOFF_REGISTRY",
        file_value=_read_optional_str(section, "registry_file", "handoff"),
        default_path=workspace_dir / "roles" / "registry.md",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="handoff.registry_file",
    )
    state_file, _ = _resolve_path_setting(
        env_key="KYMEM_HANDOFF_STATE",
        file_value=_read_optional_str(section, "state_file", "handoff"),
        default_path=workspace_dir / "roles" / "dream-state.json",
        env=env,
        home_dir=home_dir,
        file_base_dir=workspace_dir,
        field_name="handoff.state_file",
    )
    run_lock, _ = _resolve_path_setting(
        env_key="KYMEM_HANDOFF_RUN_LOCK",
        file_value=_read_optional_str(section, "run_lock", "handoff"),
        default_path=home / "handoff" / "run.lock",
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="handoff.run_lock",
    )
    io_lock, _ = _resolve_path_setting(
        env_key="KYMEM_HANDOFF_IO_LOCK",
        file_value=_read_optional_str(section, "io_lock", "handoff"),
        default_path=home / "handoff" / "io.lock",
        env=env,
        home_dir=home_dir,
        file_base_dir=home,
        field_name="handoff.io_lock",
    )
    max_lines = _read_optional_int(section, "max_lines", "handoff", minimum=1)
    link_scheme = _read_optional_str(section, "link_scheme", "handoff", allow_empty=True)

    return HandoffConfig(
        registry_file=registry_file,
        state_file=state_file,
        run_lock=run_lock,
        io_lock=io_lock,
        max_lines=40 if max_lines is None else max_lines,
        link_scheme="t3-thread://" if link_scheme is None else link_scheme,
    )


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
        env_key=("KYMEM_RECALL_SOCKET", "BGE_RECALL_SOCKET"),
        file_value=file_socket,
        default_path=home / "recall" / "bge.sock",
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="recall.socket",
    )
    recall_index, index_source = _resolve_path_setting(
        env_key=("KYMEM_RECALL_INDEX", "KYMEM_RECALL_VECTORS_PATH", "BGE_RECALL_VECTORS_PATH"),
        file_value=file_index,
        default_path=home / "recall" / "index.bin",
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="recall.index",
    )

    recall_daemon_bin, daemon_bin_source = _resolve_optional_path(
        env_keys=("KYMEM_RECALL_DAEMON_BIN",),
        file_value=file_daemon_bin,
        env=env_map,
        home_dir=resolved_home_dir,
        file_base_dir=home,
        field_name="recall.daemon_bin",
    )

    sources: dict[str, ConfigSource] = {
        "config_path": config_source,
        "home": home_source,
        "workspace_dir": workspace_source,
        "hooks_dir": hooks_source,
        "recall_socket": socket_source,
        "recall_index": index_source,
        "recall_daemon_bin": daemon_bin_source,
    }

    recall_cfg = _parse_recall_config(
        raw_data,
        home=home,
        workspace_dir=workspace_dir,
        env=env_map,
        home_dir=resolved_home_dir,
    )
    rules_cfg = _parse_rules_config(
        raw_data,
        home=home,
        workspace_dir=workspace_dir,
        env=env_map,
        home_dir=resolved_home_dir,
    )
    sync_cfg = _parse_sync_config(
        raw_data,
        home=home,
        workspace_dir=workspace_dir,
        env=env_map,
        home_dir=resolved_home_dir,
    )
    handoff_cfg = _parse_handoff_config(
        raw_data,
        home=home,
        workspace_dir=workspace_dir,
        env=env_map,
        home_dir=resolved_home_dir,
    )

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
        recall=recall_cfg,
        rules=rules_cfg,
        sync=sync_cfg,
        handoff=handoff_cfg,
    )
