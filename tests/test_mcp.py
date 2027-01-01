"""Unit and subprocess integration tests for KyMem's read-only MCP stdio server."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from kymem.config import load_config
from kymem.mcp.server import (
    SUPPORTED_PROTOCOL_VERSIONS,
    TOOL_DEFINITIONS,
    McpStdioServer,
    read_jsonrpc_message,
    resolve_safe_markdown_path,
    write_jsonrpc_message,
)


def _setup_mcp_workspace(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "workspace"
    lessons = ws / "lessons"
    refs = ws / "references"
    lessons.mkdir(parents=True)
    refs.mkdir(parents=True)

    (lessons / "INDEX.md").write_text(
        "\n".join(
            [
                "# Lessons Index",
                "",
                "## Runtime",
                "- [L-20260101-proxy](L-20260101-proxy.md) — Proxy gateway relay rule `[proxy, gateway, curl]`",
                "- [L-20260102-old](L-20260102-old.md) — Old container note `[docker, disk]`",
                "",
                "## Retired",
                "- [L-20260103-retired](L-20260103-retired.md) — Retired legacy note `[proxy, legacy]`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (refs / "INDEX.md").write_text(
        "# References\n\n## Cards\n- [C-net](C-net.md) — Network reference card `[network]`\n",
        encoding="utf-8",
    )
    (lessons / "L-20260101-proxy.md").write_text(
        "---\nstatus: active\n---\n# L-20260101-proxy\nLine 1: Use proxy gateway port 10820.\nLine 2: Keep tokens local.\n",
        encoding="utf-8",
    )
    old_lesson = lessons / "L-20260102-old.md"
    old_lesson.write_text("# L-20260102-old\nCheck docker disk usage.\n", encoding="utf-8")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).timestamp()
    os.utime(old_lesson, (old_ts, old_ts))

    (lessons / "L-20260103-retired.md").write_text(
        "# L-20260103-retired\nRetired proxy gateway checklist.\n",
        encoding="utf-8",
    )
    (refs / "C-net.md").write_text("# C-net\nReference card body.\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET_TOKEN=do-not-expose\n", encoding="utf-8")

    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\nSensitive external file.\n", encoding="utf-8")
    try:
        (lessons / "L-escape.md").symlink_to(outside)
    except OSError:
        pass

    cfg_path = tmp_path / "kymem.toml"
    cfg_path.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "home").as_posix()}"',
                f'workspace = "{ws.as_posix()}"',
                "",
                "[recall]",
                "enabled = false",
                f'state_dir = "{(tmp_path / "state").as_posix()}"',
                "stale_after_days = 45",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return ws, cfg_path


def _encode_content_length(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return f"Content-Length: {len(body)}\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n".encode("ascii") + body


def test_dual_framing_roundtrip_ndjson_and_content_length() -> None:
    msg1 = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    msg2 = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}

    buf = io.BytesIO()
    write_jsonrpc_message(buf, msg1, framing="ndjson")
    write_jsonrpc_message(buf, msg2, framing="content-length")
    buf.seek(0)

    r1 = read_jsonrpc_message(buf)
    assert r1 == (msg1, "ndjson")
    r2 = read_jsonrpc_message(buf)
    assert r2 == (msg2, "content-length")
    assert read_jsonrpc_message(buf) is None


def test_mcp_handshake_versions_and_read_only_tools_list(tmp_path: Path) -> None:
    _ws, cfg_path = _setup_mcp_workspace(tmp_path)
    cfg = load_config(cfg_path)
    server = McpStdioServer(cfg, err_stream=io.StringIO())

    for version in ("2024-11-05", "2025-03-26"):
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": f"init-{version}",
                "method": "initialize",
                "params": {"protocolVersion": version, "capabilities": {}},
            }
        )
        assert resp is not None
        assert resp["result"]["protocolVersion"] == version
        assert resp["result"]["serverInfo"]["name"] == "kymem"

    # Unknown future version negotiates to latest supported version.
    resp_fallback = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": "init-fallback",
            "method": "initialize",
            "params": {"protocolVersion": "2099-01-01"},
        }
    )
    assert resp_fallback is not None
    assert resp_fallback["result"]["protocolVersion"] == SUPPORTED_PROTOCOL_VERSIONS[0]

    # Notification must produce no response.
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # ping
    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    # tools/list exposes strictly 4 read-only tools.
    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    tools = list_resp["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == ["kymem_search", "kymem_status", "kymem_stats", "kymem_read"]
    assert all(t["annotations"]["readOnlyHint"] is True for t in tools)
    assert all(t["annotations"]["destructiveHint"] is False for t in tools)
    assert len(TOOL_DEFINITIONS) == 4


def test_mcp_tools_call_search_status_stats_and_read(tmp_path: Path) -> None:
    _ws, cfg_path = _setup_mcp_workspace(tmp_path)
    cfg = load_config(cfg_path)
    server = McpStdioServer(cfg, err_stream=io.StringIO())

    def call_tool(name: str, arguments: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": f"call-{name}",
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert resp is not None and "result" in resp
        res = resp["result"]
        payload = json.loads(res["content"][0]["text"])
        return bool(res["isError"]), payload

    # kymem_search (default excludes archived/retired)
    is_err, search_data = call_tool("kymem_search", {"query": "proxy gateway 10820", "top_k": 5})
    assert is_err is False
    ids = [h["entry_id"] for h in search_data["hits"]]
    assert "L-20260101-proxy" in ids
    assert "L-20260103-retired" not in ids

    # kymem_search with include_archived=True
    is_err, arch_data = call_tool(
        "kymem_search",
        {"query": "Retired proxy gateway checklist", "top_k": 5, "include_archived": True},
    )
    assert is_err is False
    assert any(h["entry_id"] == "L-20260103-retired" for h in arch_data["hits"])

    # kymem_status
    is_err, status_data = call_tool("kymem_status", {})
    assert is_err is False
    assert "workspace" in status_data
    assert "recall" in status_data

    # kymem_stats
    is_err, stats_data = call_tool("kymem_stats", {"stale_days": 45, "top": 5})
    assert is_err is False
    assert stats_data["total"] == 4
    assert stats_data["counts"]["stale"] == 1
    assert stats_data["counts"]["archived"] == 1

    # kymem_read by ID and by relative path with line slicing
    is_err, read_by_id = call_tool(
        "kymem_read", {"id": "L-20260101-proxy", "start_line": 4, "end_line": 6}
    )
    assert is_err is False
    assert read_by_id["path"] == "lessons/L-20260101-proxy.md"
    assert "proxy gateway port 10820" in read_by_id["content"]

    is_err, read_by_rel = call_tool("kymem_read", {"id": "references/C-net.md", "max_chars": 200})
    assert is_err is False
    assert "Reference card body" in read_by_rel["content"]

    # Unknown tool rejected cleanly
    is_err, unknown = call_tool("kymem_delete", {"id": "L-20260101-proxy"})
    assert is_err is True
    assert "Unknown tool" in unknown["error"]


def test_kymem_read_blocks_path_traversal_symlink_and_non_markdown(tmp_path: Path) -> None:
    ws, cfg_path = _setup_mcp_workspace(tmp_path)
    cfg = load_config(cfg_path)

    for forbidden in (
        "../outside.md",
        "../../etc/passwd",
        "/etc/passwd",
        str(tmp_path / "outside.md"),
        "~/secret.md",
        ".env",
        "lessons/../../outside.md",
        "L-20260101-proxy\x00.md",
    ):
        with pytest.raises((PermissionError, ValueError)):
            resolve_safe_markdown_path(cfg, forbidden)

    symlink_target = ws / "lessons" / "L-escape.md"
    if symlink_target.is_symlink():
        with pytest.raises(PermissionError):
            resolve_safe_markdown_path(cfg, "lessons/L-escape.md")
        with pytest.raises(PermissionError):
            resolve_safe_markdown_path(cfg, "L-escape")


def test_mcp_subprocess_ndjson_and_content_length_clean_stdout(tmp_path: Path) -> None:
    _ws, cfg_path = _setup_mcp_workspace(tmp_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")

    # 1. NDJSON subprocess roundtrip + path traversal denial
    ndjson_requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "kymem_search",
                "arguments": {"query": "proxy gateway 10820", "lexical_only": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "kymem_read",
                "arguments": {"id": "../outside.md"},
            },
        },
    ]
    stdin_bytes = b"".join(
        json.dumps(req, ensure_ascii=False).encode("utf-8") + b"\n"
        for req in ndjson_requests
    )
    proc = subprocess.run(
        [sys.executable, "-m", "kymem.cli", "--config", str(cfg_path), "mcp"],
        input=stdin_bytes,
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )
    stdout_lines = [line for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    # Strictly 4 JSON-RPC responses (notification produces none) and zero stray logs on stdout.
    assert len(stdout_lines) == 4
    responses = [json.loads(line) for line in stdout_lines]
    assert [r["id"] for r in responses] == [1, 2, 3, 4]
    assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
    assert len(responses[1]["result"]["tools"]) == 4
    search_payload = json.loads(responses[2]["result"]["content"][0]["text"])
    assert any(h["entry_id"] == "L-20260101-proxy" for h in search_payload["hits"])
    assert responses[3]["result"]["isError"] is True
    assert "Access denied" in responses[3]["result"]["content"][0]["text"]
    # Logs go exclusively to stderr.
    assert "[kymem-mcp]" in proc.stderr.decode("utf-8")

    # 2. Content-Length framing subprocess roundtrip
    cl_input = (
        _encode_content_length(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        + _encode_content_length({"jsonrpc": "2.0", "id": 11, "method": "ping"})
    )
    proc_cl = subprocess.run(
        [sys.executable, "-m", "kymem.cli", "--config", str(cfg_path), "mcp"],
        input=cl_input,
        capture_output=True,
        env=env,
        timeout=15,
        check=True,
    )
    out_stream = io.BytesIO(proc_cl.stdout)
    r10 = read_jsonrpc_message(out_stream)
    r11 = read_jsonrpc_message(out_stream)
    assert r10 is not None and r10[1] == "content-length"
    assert r10[0]["id"] == 10 and r10[0]["result"]["protocolVersion"] == "2024-11-05"
    assert r11 == ({"jsonrpc": "2.0", "id": 11, "result": {}}, "content-length")
    assert read_jsonrpc_message(out_stream) is None
