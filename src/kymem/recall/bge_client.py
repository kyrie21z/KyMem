"""Unix domain socket client and lazy launcher for the local BGE recall daemon."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import stat
import time
from typing import Any

from kymem.config import KyMemConfig
from kymem.recall.state import log_hook_event

_MAX_RESPONSE_BYTES = 131_072
_READ_CHUNK_BYTES = 16_384


def truncate_query_for_bge(query: str, *, max_chars: int = 480) -> str:
    """Bounded query truncation preserving head (~75%) and last up to 3 lines for huge prompts."""
    text = query.strip()
    if len(text) <= max_chars:
        return text

    if len(text) > 5120:
        head_raw = text[:4096]
        tail_raw = text[-1024:]
        head_lines = [line.strip() for line in head_raw.splitlines() if line.strip()]
        tail_lines = [line.strip() for line in tail_raw.splitlines() if line.strip()][-3:]
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        head_lines = lines
        tail_lines = lines[-3:] if len(lines) > 3 else []

    head_budget = max(64, int(max_chars * 0.75))
    head_parts: list[str] = []
    head_len = 0
    seen: set[str] = set()
    for line in head_lines:
        if line in seen:
            continue
        sep = 1 if head_parts else 0
        if head_len + sep + len(line) > head_budget:
            remaining = head_budget - head_len - sep
            if remaining > 20 and not head_parts:
                head_parts.append(line[:remaining].rstrip())
                head_len += len(head_parts[-1])
            break
        head_parts.append(line)
        seen.add(line)
        head_len += sep + len(line)

    tail_budget = max(0, max_chars - head_len - (1 if head_parts else 0))
    tail_parts: list[str] = []
    tail_len = 0
    for line in tail_lines:
        if line in seen:
            continue
        sep = 1 if tail_parts else 0
        if tail_len + sep + len(line) > tail_budget:
            remaining = tail_budget - tail_len - sep
            if remaining > 20:
                tail_parts.append(line[:remaining].rstrip())
            break
        tail_parts.append(line)
        seen.add(line)
        tail_len += sep + len(line)

    combined = "\n".join(head_parts + tail_parts).strip()
    if not combined:
        return text[:max_chars].strip()
    return combined[:max_chars]


def _read_unix_json_response(client: socket.socket, deadline: float) -> dict[str, Any]:
    buf = bytearray()
    while len(buf) < _MAX_RESPONSE_BYTES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out reading response from recall daemon")
        client.settimeout(remaining)
        chunk = client.recv(min(_READ_CHUNK_BYTES, _MAX_RESPONSE_BYTES - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
        nl_idx = buf.find(b"\n")
        if nl_idx != -1:
            line = bytes(buf[:nl_idx]).decode("utf-8", errors="replace").strip()
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError("Recall daemon response must be a JSON object")
            return parsed

    if not buf:
        raise OSError("Empty response from recall daemon")
    parsed = json.loads(bytes(buf).decode("utf-8", errors="replace").strip())
    if not isinstance(parsed, dict):
        raise ValueError("Recall daemon response must be a JSON object")
    return parsed


def send_unix_json(
    sock_path: Path,
    payload: dict[str, Any],
    *,
    timeout_s: float,
) -> dict[str, Any]:
    """Send one NDJSON request over a Unix domain stream socket and parse one JSON line."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise OSError("AF_UNIX not supported on this platform")

    st = os.stat(sock_path)
    if not stat.S_ISSOCK(st.st_mode):
        raise OSError(f"Not a Unix domain socket: {sock_path}")

    deadline = time.monotonic() + max(0.01, timeout_s)
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

    with socket.socket(af_unix, socket.SOCK_STREAM) as client:
        client.settimeout(max(0.01, deadline - time.monotonic()))
        client.connect(str(sock_path))
        client.sendall(encoded)
        try:
            client.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        return _read_unix_json_response(client, deadline)


def probe_unix_socket(sock_path: Path, *, timeout_s: float = 0.05) -> bool:
    """Return True if a live Unix domain socket accepts connections at ``sock_path``."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        return False
    try:
        st = os.stat(sock_path)
    except OSError:
        return False
    if not stat.S_ISSOCK(st.st_mode):
        return False
    try:
        with socket.socket(af_unix, socket.SOCK_STREAM) as client:
            client.settimeout(max(0.01, timeout_s))
            client.connect(str(sock_path))
        return True
    except OSError:
        return False


def _nvm_version_key(path: Path) -> tuple[int, ...]:
    version_dir = path.parent.parent.name.lstrip("v")
    parts: list[int] = []
    for piece in version_dir.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def find_node_bin(configured_bin: Path | None = None) -> Path | None:
    """Locate a usable Node.js binary: explicit config -> PATH -> newest nvm version."""
    import shutil

    if configured_bin is not None:
        if configured_bin.is_file() and os.access(configured_bin, os.X_OK):
            return configured_bin
        return None

    which_node = shutil.which("node")
    if which_node:
        return Path(which_node)

    nvm_dir = Path.home() / ".nvm" / "versions" / "node"
    if nvm_dir.is_dir():
        candidates = sorted(nvm_dir.glob("*/bin/node"), key=_nvm_version_key, reverse=True)
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def build_daemon_env(config: KyMemConfig) -> dict[str, str]:
    """Build environment variables passed when launching the local BGE recall daemon."""
    env = dict(os.environ)
    recall = config.recall
    sock = str(config.recall_socket)

    env["KYMEM_HOME"] = str(config.home)
    env["KYMEM_WORKSPACE"] = str(config.workspace_dir)
    env["KYMEM_RECALL_SOCKET"] = sock
    env["BGE_RECALL_SOCKET"] = sock
    env["KYMEM_RECALL_INDEX"] = str(config.recall_index)
    env["KYMEM_RECALL_VECTORS_PATH"] = str(config.recall_index)
    env["KYMEM_RECALL_CACHE_ROOT"] = str(recall.cache_root)
    env["KYMEM_RECALL_HF_CACHE"] = str(recall.hf_cache_dir)
    env["KYMEM_RECALL_RUNTIME_DIR"] = str(recall.runtime_dir)
    env["KYMEM_RECALL_LESSONS_INDEX"] = str(recall.lessons_dir / "INDEX.md")
    env["KYMEM_RECALL_REFS_INDEX"] = str(recall.references_dir / "INDEX.md")
    env["KYMEM_RECALL_TRIGGERS_PATH"] = str(recall.triggers_path)
    if "BGE_RECALL_LOG_PATH" not in env and "KYMEM_RECALL_DAEMON_LOG_PATH" not in env:
        env["KYMEM_RECALL_DAEMON_LOG_PATH"] = str(config.recall_socket.parent / "daemon.log")
    env["KYMEM_RECALL_IDLE_TTL_MS"] = str(recall.idle_ttl_ms)
    env["KYMEM_RECALL_STAT_CHECK_INTERVAL_MS"] = str(recall.stat_check_interval_ms)
    env["KYMEM_RECALL_MODEL_ID"] = recall.model_id
    env["KYMEM_RECALL_MODEL_DIM"] = str(recall.model_dim)
    if recall.query_prefix:
        env["KYMEM_RECALL_QUERY_PREFIX"] = recall.query_prefix
    if recall.snippet_label:
        env["KYMEM_RECALL_SNIPPET_LABEL"] = recall.snippet_label
    return env


def ensure_bge_daemon(config: KyMemConfig, *, deadline_s: float) -> bool:
    """Lazily start the BGE recall daemon under an exclusive non-blocking start lock."""
    import fcntl
    import subprocess

    sock_path = config.recall_socket
    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        st = None
    except OSError:
        return False

    if st is not None and not stat.S_ISSOCK(st.st_mode):
        return False

    if probe_unix_socket(sock_path, timeout_s=0.05):
        return True

    daemon_script = config.resolved_daemon_bin()
    node_bin = find_node_bin(config.recall.node_bin)
    if node_bin is None or not daemon_script.is_file():
        return False

    try:
        sock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False

    lock_path = Path(f"{sock_path}.start.lock")
    lock_fd = None
    acquired = False
    try:
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            acquired = False

        if acquired and not probe_unix_socket(sock_path, timeout_s=0.05):
            try:
                subprocess.Popen(
                    [str(node_bin), str(daemon_script)],
                    env=build_daemon_env(config),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    close_fds=True,
                )
            except OSError as exc:
                log_hook_event(config.recall.log_path, "bge_spawn_err", error=str(exc))
                return False

        while time.monotonic() < deadline_s:
            if probe_unix_socket(sock_path, timeout_s=min(0.05, max(0.01, deadline_s - time.monotonic()))):
                return True
            time.sleep(0.025)
        return probe_unix_socket(sock_path, timeout_s=0.05)
    finally:
        if lock_fd is not None:
            try:
                if acquired:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


def query_bge_daemon(
    config: KyMemConfig,
    query: str,
    *,
    project_slug: str | None = None,
    top_k: int | None = None,
    allow_spawn: bool = True,
) -> dict[str, Any] | None:
    """Query the BGE UDS daemon with fail-open semantics and optional lazy cold-start."""
    if not config.recall.enabled:
        return None

    sock_path = config.recall_socket
    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        st = None
    except OSError:
        return None

    if st is not None and not stat.S_ISSOCK(st.st_mode):
        log_hook_event(config.recall.log_path, "bge_fail_open", reason="not_a_socket")
        return None

    payload = {
        "op": "query",
        "query": truncate_query_for_bge(query),
        "project_slug": project_slug or "",
        "top_k": top_k if top_k is not None else config.recall.top_k,
    }

    try:
        resp = send_unix_json(sock_path, payload, timeout_s=config.recall.hot_timeout_s)
        if resp.get("ok") and not resp.get("degraded"):
            return resp
        log_hook_event(
            config.recall.log_path,
            "bge_fail_open",
            reason=str(resp.get("error") or "degraded"),
        )
        return None
    except (FileNotFoundError, ConnectionRefusedError):
        if not allow_spawn:
            return None
    except (OSError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        log_hook_event(config.recall.log_path, "bge_fail_open", reason=type(exc).__name__)
        return None

    deadline = time.monotonic() + config.recall.cold_timeout_s
    if not ensure_bge_daemon(config, deadline_s=deadline):
        log_hook_event(config.recall.log_path, "bge_fail_open", reason="cold_start_timeout")
        return None

    remaining = deadline - time.monotonic()
    if remaining <= 0.02:
        log_hook_event(config.recall.log_path, "bge_fail_open", reason="cold_budget_exhausted")
        return None

    try:
        resp = send_unix_json(sock_path, payload, timeout_s=remaining)
        if resp.get("ok") and not resp.get("degraded"):
            return resp
        return None
    except (OSError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        log_hook_event(config.recall.log_path, "bge_fail_open", reason=type(exc).__name__)
        return None


class _PendingBgeQuery:
    """In-flight non-blocking UDS request allowing BGE embedding to overlap local lexical work."""

    __slots__ = ("client", "deadline", "payload", "needs_spawn", "failed_reason")

    def __init__(
        self,
        *,
        client: socket.socket | None,
        deadline: float,
        payload: dict[str, Any],
        needs_spawn: bool = False,
        failed_reason: str | None = None,
    ) -> None:
        self.client = client
        self.deadline = deadline
        self.payload = payload
        self.needs_spawn = needs_spawn
        self.failed_reason = failed_reason


def start_bge_query(
    config: KyMemConfig,
    query: str,
    *,
    project_slug: str | None = None,
    top_k: int | None = None,
) -> _PendingBgeQuery | None:
    """Initiate a hot BGE UDS query so daemon embedding overlaps local corpus/BM25 work."""
    if not config.recall.enabled:
        return None

    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        return None

    sock_path = config.recall_socket
    payload = {
        "op": "query",
        "query": truncate_query_for_bge(query),
        "project_slug": project_slug or "",
        "top_k": top_k if top_k is not None else config.recall.top_k,
    }
    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        return _PendingBgeQuery(client=None, deadline=0.0, payload=payload, needs_spawn=True)
    except OSError:
        return None

    if not stat.S_ISSOCK(st.st_mode):
        log_hook_event(config.recall.log_path, "bge_fail_open", reason="not_a_socket")
        return None

    deadline = time.monotonic() + max(0.01, config.recall.hot_timeout_s)
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    client = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        client.settimeout(max(0.01, deadline - time.monotonic()))
        client.connect(str(sock_path))
        client.sendall(encoded)
        try:
            client.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        return _PendingBgeQuery(client=client, deadline=deadline, payload=payload)
    except (FileNotFoundError, ConnectionRefusedError):
        client.close()
        return _PendingBgeQuery(client=None, deadline=0.0, payload=payload, needs_spawn=True)
    except (OSError, TimeoutError) as exc:
        client.close()
        return _PendingBgeQuery(
            client=None,
            deadline=0.0,
            payload=payload,
            failed_reason=type(exc).__name__,
        )


def finish_bge_query(
    config: KyMemConfig,
    pending: _PendingBgeQuery | None,
    *,
    allow_spawn: bool = True,
) -> dict[str, Any] | None:
    """Complete an in-flight BGE UDS query with optional cold-start fallback."""
    if pending is None:
        return None

    if pending.failed_reason is not None:
        log_hook_event(config.recall.log_path, "bge_fail_open", reason=pending.failed_reason)
        return None

    needs_spawn = pending.needs_spawn
    if pending.client is not None:
        try:
            resp = _read_unix_json_response(pending.client, pending.deadline)
            if resp.get("ok") and not resp.get("degraded"):
                return resp
            log_hook_event(
                config.recall.log_path,
                "bge_fail_open",
                reason=str(resp.get("error") or "degraded"),
            )
            return None
        except (FileNotFoundError, ConnectionRefusedError):
            needs_spawn = True
        except (OSError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            log_hook_event(config.recall.log_path, "bge_fail_open", reason=type(exc).__name__)
            return None
        finally:
            try:
                pending.client.close()
            except OSError:
                pass

    if not needs_spawn or not allow_spawn:
        return None

    deadline = time.monotonic() + config.recall.cold_timeout_s
    if not ensure_bge_daemon(config, deadline_s=deadline):
        log_hook_event(config.recall.log_path, "bge_fail_open", reason="cold_start_timeout")
        return None

    remaining = deadline - time.monotonic()
    if remaining <= 0.02:
        log_hook_event(config.recall.log_path, "bge_fail_open", reason="cold_budget_exhausted")
        return None

    try:
        resp = send_unix_json(config.recall_socket, pending.payload, timeout_s=remaining)
        if resp.get("ok") and not resp.get("degraded"):
            return resp
        return None
    except (OSError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        log_hook_event(config.recall.log_path, "bge_fail_open", reason=type(exc).__name__)
        return None


def health_bge_daemon(config: KyMemConfig, *, timeout_s: float = 0.25) -> dict[str, Any] | None:
    """Query the BGE daemon health endpoint without spawning a new process."""
    try:
        resp = send_unix_json(config.recall_socket, {"op": "health"}, timeout_s=timeout_s)
    except (OSError, TimeoutError, ValueError, json.JSONDecodeError):
        return None
    if resp.get("ok"):
        return resp
    return None
