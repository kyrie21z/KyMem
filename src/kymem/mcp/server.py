"""Pure-stdlib read-only MCP stdio server (JSON-RPC 2.0 over NDJSON or Content-Length)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, BinaryIO, Literal, TextIO

from kymem import __version__
from kymem.config import KyMemConfig
from kymem.probe import collect_status
from kymem.recall.corpus import load_corpus_documents
from kymem.recall.hook import RecallEngine
from kymem.recall.lifecycle import collect_lifecycle_stats

FramingMode = Literal["ndjson", "content-length"]

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")
_MAX_MESSAGE_BYTES = 4 * 1024 * 1024
_DEFAULT_READ_MAX_CHARS = 4000
_MAX_READ_CHARS = 20000

_ERR_PARSE = -32700
_ERR_INVALID_REQUEST = -32600
_ERR_METHOD_NOT_FOUND = -32601
_ERR_INVALID_PARAMS = -32602
_ERR_INTERNAL = -32603

_READ_ONLY_ANNOTATIONS: dict[str, bool] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "kymem_search",
        "description": (
            "Search the local KyMem Markdown knowledge base using three-channel hybrid recall "
            "(verbatim signatures, CJK 2-gram BM25, and optional local BGE semantic embeddings) "
            "with RRF fusion, MMR deduplication, and lifecycle staleness decay."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query text, error signature, or knowledge ID.",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum number of hits to return.",
                },
                "include_archived": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include archived or retired entries in search results.",
                },
                "project": {
                    "type": "string",
                    "description": "Optional project slug for relevance boost.",
                },
                "lexical_only": {
                    "type": "boolean",
                    "default": False,
                    "description": "Bypass BGE semantic daemon and use offline lexical + signature recall only.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "kymem_status",
        "description": (
            "Return read-only health and configuration status of the local KyMem workspace, "
            "hooks directory, and BGE recall daemon."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "kymem_stats",
        "description": (
            "Return read-only lifecycle statistics including hottest entries, "
            "stale/long-unused candidates, and active/stale/archived counts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "stale_days": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Override the unused-days threshold for stale classification.",
                },
                "top": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 10,
                    "description": "Maximum number of hottest entries to return.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "kymem_read",
        "description": (
            "Read a Markdown knowledge document snippet by lesson/reference ID or workspace-relative "
            "path. Strictly read-only and confined to configured KyMem workspace directories."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Lesson/reference ID (e.g. L-20260101-topic, C-card) or workspace-relative .md path.",
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 100,
                    "maximum": _MAX_READ_CHARS,
                    "default": _DEFAULT_READ_MAX_CHARS,
                    "description": "Maximum characters to return from the document.",
                },
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional 1-indexed first line to read (inclusive).",
                },
                "end_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional 1-indexed last line to read (inclusive).",
                },
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
)


class _JsonRpcParseError(ValueError):
    """Raised when incoming stdio transport framing or JSON cannot be parsed."""

    def __init__(self, message: str, *, framing: FramingMode = "ndjson") -> None:
        super().__init__(message)
        self.framing = framing


def read_jsonrpc_message(stream: BinaryIO) -> tuple[Any, FramingMode] | None:
    """Read one JSON-RPC message using either NDJSON or Content-Length framing.

    Returns ``None`` on clean EOF. Raises ``_JsonRpcParseError`` on malformed input.
    """
    while True:
        first_line = stream.readline(_MAX_MESSAGE_BYTES + 1)
        if not first_line:
            return None
        if len(first_line) > _MAX_MESSAGE_BYTES:
            raise _JsonRpcParseError("Incoming frame exceeds maximum size", framing="ndjson")
        stripped = first_line.strip()
        if not stripped:
            continue
        break

    # NDJSON framing: single-line JSON object or array.
    if stripped.startswith((b"{", b"[")):
        try:
            payload = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _JsonRpcParseError(f"Invalid JSON payload: {exc}", framing="ndjson") from exc
        return payload, "ndjson"

    # Content-Length framing (LSP / header-delimited stdio).
    headers: dict[str, str] = {}
    line = first_line
    while True:
        try:
            text_line = line.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise _JsonRpcParseError("Non-ASCII transport header", framing="content-length") from exc
        if ":" not in text_line:
            raise _JsonRpcParseError(
                f"Expected JSON payload or Content-Length header, got: {text_line[:64]!r}",
                framing="ndjson",
            )
        name, value = text_line.split(":", 1)
        headers[name.strip().lower()] = value.strip()

        next_line = stream.readline(4096)
        if not next_line:
            raise _JsonRpcParseError("Unexpected EOF while reading headers", framing="content-length")
        if next_line in (b"\r\n", b"\n"):
            break
        line = next_line

    raw_length = headers.get("content-length")
    if raw_length is None:
        raise _JsonRpcParseError("Missing Content-Length header", framing="content-length")
    try:
        content_length = int(raw_length)
    except ValueError as exc:
        raise _JsonRpcParseError(
            f"Invalid Content-Length header: {raw_length!r}", framing="content-length"
        ) from exc
    if content_length <= 0 or content_length > _MAX_MESSAGE_BYTES:
        raise _JsonRpcParseError(
            f"Content-Length out of bounds: {content_length}", framing="content-length"
        )

    body = stream.read(content_length)
    if len(body) < content_length:
        raise _JsonRpcParseError("Unexpected EOF while reading Content-Length body", framing="content-length")

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _JsonRpcParseError(f"Invalid JSON body: {exc}", framing="content-length") from exc
    return payload, "content-length"


def write_jsonrpc_message(
    stream: BinaryIO,
    payload: Mapping[str, Any],
    *,
    framing: FramingMode = "ndjson",
) -> None:
    """Serialize and flush one JSON-RPC message in the selected framing mode."""
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def _allowed_workspace_roots(config: KyMemConfig) -> tuple[Path, ...]:
    candidates: list[Path] = [
        config.workspace_dir,
        config.recall.lessons_dir,
        config.recall.references_dir,
        config.recall.projects_dir,
        *config.recall.exact_id_dirs.values(),
    ]
    roots: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve(strict=False)
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return tuple(roots)


def _is_within_roots(path: Path, roots: Sequence[Path]) -> bool:
    for root in roots:
        if path.is_relative_to(root):
            return True
    return False


def _validate_readable_markdown(
    candidate: Path,
    allowed_roots: Sequence[Path],
) -> Path:
    lexical_resolved = candidate.resolve(strict=False)
    if not _is_within_roots(lexical_resolved, allowed_roots):
        raise PermissionError("Access denied: path outside allowed workspace directories.")
    if not candidate.exists():
        raise FileNotFoundError(f"Document not found: {candidate.name}")
    real_path = candidate.resolve(strict=True)
    if not _is_within_roots(real_path, allowed_roots):
        raise PermissionError("Access denied: symlink target outside allowed workspace directories.")
    if not real_path.is_file():
        raise ValueError("Target path is not a regular file.")
    if real_path.suffix.lower() != ".md":
        raise PermissionError("Access denied: only Markdown (.md) files can be read.")
    return real_path


def resolve_safe_markdown_path(config: KyMemConfig, identifier: str) -> Path:
    """Resolve a lesson/ref ID or workspace-relative path strictly inside allowed roots."""
    raw = identifier.strip()
    if not raw or "\x00" in raw:
        raise ValueError("Document id must be a non-empty string without null bytes.")

    allowed_roots = _allowed_workspace_roots(config)
    normalized = raw.replace("\\", "/")

    looks_like_path = (
        "/" in normalized
        or ".." in normalized
        or normalized.startswith(("~", "."))
        or normalized.lower().endswith(".md")
    )

    if looks_like_path:
        if normalized.startswith("~"):
            raise PermissionError("Access denied: tilde expansion is not permitted.")
        path_obj = Path(normalized)
        candidate = path_obj if path_obj.is_absolute() else (config.workspace_dir / path_obj)
        return _validate_readable_markdown(candidate, allowed_roots)

    # Lookup by indexed entry_id or canonical key (including retired/archived entries).
    docs = load_corpus_documents(config.recall, include_retired=True)
    for doc in docs:
        if doc.entry_id == raw or doc.key == raw:
            return _validate_readable_markdown(doc.target, allowed_roots)

    # Fallback: direct <id>.md check inside configured knowledge directories.
    search_dirs: list[Path] = [
        config.recall.lessons_dir,
        config.recall.references_dir,
        *config.recall.exact_id_dirs.values(),
    ]
    for directory in search_dirs:
        candidate = directory / f"{raw}.md"
        if candidate.exists():
            return _validate_readable_markdown(candidate, allowed_roots)

    raise FileNotFoundError(f"Knowledge entry not found: {raw}")


def _parse_optional_int(
    args: Mapping[str, Any],
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    default: int | None = None,
) -> int | None:
    if name not in args or args[name] is None:
        return default
    val = args[name]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer.")
    if minimum is not None and val < minimum:
        raise ValueError(f"Parameter '{name}' must be >= {minimum}.")
    if maximum is not None and val > maximum:
        raise ValueError(f"Parameter '{name}' must be <= {maximum}.")
    return val


def _parse_optional_bool(args: Mapping[str, Any], name: str, *, default: bool = False) -> bool:
    if name not in args or args[name] is None:
        return default
    val = args[name]
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean.")
    return val


class McpStdioServer:
    """Zero-dependency read-only MCP stdio server."""

    def __init__(
        self,
        config: KyMemConfig,
        *,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
        err_stream: TextIO | None = None,
        log_file: Path | None = None,
    ) -> None:
        self.config = config
        self._in = in_stream if in_stream is not None else sys.stdin.buffer
        self._out = out_stream if out_stream is not None else sys.stdout.buffer
        self._err = err_stream if err_stream is not None else sys.stderr
        self._log_file = log_file
        self._engine = RecallEngine(config)
        self._initialized = False
        self._protocol_version = SUPPORTED_PROTOCOL_VERSIONS[0]

    def _log(self, level: str, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] [kymem-mcp] [{level}] {message}\n"
        if self._log_file is not None:
            try:
                self._log_file.parent.mkdir(parents=True, exist_ok=True)
                with self._log_file.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                return
            except OSError:
                pass
        try:
            self._err.write(line)
            self._err.flush()
        except OSError:
            pass

    @staticmethod
    def _error_response(
        req_id: Any, code: int, message: str, *, data: Any = None
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    @staticmethod
    def _result_response(req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _tool_text_result(data: Mapping[str, Any], *, is_error: bool = False) -> dict[str, Any]:
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(data, ensure_ascii=False, indent=2),
                }
            ],
            "isError": is_error,
        }

    def _handle_initialize(self, params: Mapping[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
            negotiated = requested
        else:
            negotiated = SUPPORTED_PROTOCOL_VERSIONS[0]
        self._protocol_version = negotiated
        self._initialized = True
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
            },
            "serverInfo": {
                "name": "kymem",
                "version": __version__,
            },
            "instructions": (
                "Read-only local Markdown context and hybrid-recall server. "
                "Use kymem_search to retrieve relevant knowledge, kymem_read to inspect "
                "allowed Markdown documents, and kymem_status/kymem_stats for diagnostics."
            ),
        }

    def _tool_search(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Parameter 'query' must be a non-empty string.")
        top_k = _parse_optional_int(args, "top_k", minimum=1, maximum=20, default=None)
        include_archived = _parse_optional_bool(args, "include_archived", default=False)
        lexical_only = _parse_optional_bool(args, "lexical_only", default=False)
        project = args.get("project")
        if project is not None and not isinstance(project, str):
            raise ValueError("Parameter 'project' must be a string.")

        resp = self._engine.search(
            query,
            project_slug=project.strip() if isinstance(project, str) and project.strip() else None,
            top_k=top_k,
            lexical_only=lexical_only,
            allow_spawn=True,
            include_archived=include_archived,
        )
        return resp.to_dict()

    def _tool_status(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        return collect_status(self.config).to_dict()

    def _tool_stats(self, args: Mapping[str, Any]) -> dict[str, Any]:
        stale_days = _parse_optional_int(args, "stale_days", minimum=1, default=None)
        top = _parse_optional_int(args, "top", minimum=1, maximum=50, default=10)
        assert top is not None
        return collect_lifecycle_stats(
            self.config,
            stale_days=stale_days,
            top_n=top,
        ).to_dict()

    def _tool_read(self, args: Mapping[str, Any]) -> dict[str, Any]:
        identifier = args.get("id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Parameter 'id' must be a non-empty string.")
        max_chars = _parse_optional_int(
            args, "max_chars", minimum=100, maximum=_MAX_READ_CHARS, default=_DEFAULT_READ_MAX_CHARS
        )
        start_line = _parse_optional_int(args, "start_line", minimum=1, default=None)
        end_line = _parse_optional_int(args, "end_line", minimum=1, default=None)
        if start_line is not None and end_line is not None and end_line < start_line:
            raise ValueError("Parameter 'end_line' must be >= 'start_line'.")
        assert max_chars is not None

        resolved = resolve_safe_markdown_path(self.config, identifier)
        raw_text = resolved.read_text(encoding="utf-8", errors="replace")
        all_lines = raw_text.splitlines()
        total_lines = len(all_lines)

        effective_start = start_line or 1
        effective_end = min(total_lines, end_line) if end_line is not None else total_lines
        if effective_start > total_lines:
            sliced = ""
            returned_range: list[int] = []
        else:
            sliced = "\n".join(all_lines[effective_start - 1 : effective_end])
            returned_range = [effective_start, effective_end]

        truncated = False
        if len(sliced) > max_chars:
            sliced = sliced[:max_chars]
            truncated = True

        ws_root = self.config.workspace_dir.resolve(strict=False)
        try:
            display_path = str(resolved.relative_to(ws_root))
        except ValueError:
            display_path = resolved.name

        return {
            "id": identifier.strip(),
            "path": display_path,
            "total_lines": total_lines,
            "returned_lines": returned_range,
            "truncated": truncated,
            "content": sliced,
        }

    def _handle_tools_call(self, params: Mapping[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tools/call requires a non-empty tool 'name'.")
        raw_args = params.get("arguments")
        if raw_args is None:
            args: Mapping[str, Any] = {}
        elif isinstance(raw_args, Mapping):
            args = raw_args
        else:
            raise ValueError("tools/call 'arguments' must be a JSON object.")

        handlers = {
            "kymem_search": self._tool_search,
            "kymem_status": self._tool_status,
            "kymem_stats": self._tool_stats,
            "kymem_read": self._tool_read,
        }
        handler = handlers.get(name)
        if handler is None:
            return self._tool_text_result(
                {"error": f"Unknown tool: {name}. Available read-only tools: {', '.join(handlers)}."},
                is_error=True,
            )

        try:
            result = handler(args)
        except (PermissionError, FileNotFoundError, ValueError) as exc:
            return self._tool_text_result({"error": str(exc)}, is_error=True)
        return self._tool_text_result(result, is_error=False)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one decoded JSON-RPC 2.0 message and return an optional response."""
        if not isinstance(message, Mapping):
            return self._error_response(None, _ERR_INVALID_REQUEST, "JSON-RPC message must be an object.")

        if message.get("jsonrpc") != "2.0":
            return self._error_response(
                message.get("id"), _ERR_INVALID_REQUEST, "Invalid or missing jsonrpc version (expected '2.0')."
            )

        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")

        if not isinstance(method, str) or not method:
            return (
                self._error_response(req_id, _ERR_INVALID_REQUEST, "Missing or invalid 'method'.")
                if has_id
                else None
            )

        # JSON-RPC notifications carry no id and must never produce a response.
        if not has_id:
            if method == "notifications/initialized":
                self._initialized = True
            return None

        raw_params = message.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            return self._error_response(req_id, _ERR_INVALID_PARAMS, "Request 'params' must be an object.")

        try:
            if method == "initialize":
                return self._result_response(req_id, self._handle_initialize(params))
            if method == "ping":
                return self._result_response(req_id, {})
            if method == "tools/list":
                return self._result_response(req_id, {"tools": list(TOOL_DEFINITIONS)})
            if method == "tools/call":
                return self._result_response(req_id, self._handle_tools_call(params))
            return self._error_response(req_id, _ERR_METHOD_NOT_FOUND, f"Method not found: {method}")
        except ValueError as exc:
            return self._error_response(req_id, _ERR_INVALID_PARAMS, str(exc))
        except Exception as exc:  # pragma: no cover - defensive boundary guard
            self._log("error", f"Unhandled error in method {method}: {exc}")
            return self._error_response(req_id, _ERR_INTERNAL, "Internal server error.")

    def serve_forever(self) -> int:
        """Read and serve JSON-RPC requests until stdin reaches EOF."""
        self._log("info", f"Starting read-only MCP stdio server (kymem {__version__})")
        while True:
            try:
                incoming = read_jsonrpc_message(self._in)
            except _JsonRpcParseError as exc:
                self._log("warn", f"Parse error: {exc}")
                write_jsonrpc_message(
                    self._out,
                    self._error_response(None, _ERR_PARSE, str(exc)),
                    framing=exc.framing,
                )
                continue
            except OSError as exc:
                self._log("error", f"I/O error reading stdin: {exc}")
                return 1

            if incoming is None:
                self._log("info", "EOF on stdin; shutting down cleanly.")
                return 0

            message, framing = incoming
            response = self.handle_message(message)
            if response is not None:
                try:
                    write_jsonrpc_message(self._out, response, framing=framing)
                except BrokenPipeError:
                    return 0
                except OSError as exc:
                    self._log("error", f"I/O error writing stdout: {exc}")
                    return 1


def run_mcp_stdio(config: KyMemConfig, *, log_file: Path | None = None) -> int:
    """Run the MCP stdio server while redirecting stray Python stdout prints to stderr."""
    raw_stdout_buffer = sys.stdout.buffer
    raw_stdin_buffer = sys.stdin.buffer
    original_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        server = McpStdioServer(
            config,
            in_stream=raw_stdin_buffer,
            out_stream=raw_stdout_buffer,
            err_stream=sys.stderr,
            log_file=log_file,
        )
        return server.serve_forever()
    finally:
        sys.stdout = original_stdout
