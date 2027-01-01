# KyMem

Local-first Markdown context, hybrid-recall, and read-only MCP engine for personal AI agents.

KyMem keeps plain Markdown files on disk as the sole source of truth. Instead of running a heavy external vector-database server, it combines zero-dependency Python tooling (Python 3.11+ stdlib only) with a lightweight local BGE Unix-socket daemon, in-memory CJK 2-gram BM25, verbatim error/code signature matching, lifecycle staleness decay, and a standard read-only MCP stdio server.

## Core Design

- **Markdown-First Truth**: Canonical notes, lessons, and reference cards live as plain Markdown files outside the KyMem repository. Derived caches and hit telemetry are disposable and never silently mutate original Markdown files.
- **Zero External Database Servers & Zero Python Runtime Dependencies**: No Docker, Qdrant, Milvus, Chroma, SQLite FTS5, or cloud memory service. `pip install -e .` installs with `dependencies = []`.
- **Three-Channel Hybrid Recall (RRF + MMR)**:
  - **Verbatim signatures**: Exact knowledge IDs (`L-*`, `C-*`, `R-*`, `P-*`), error codes, shared libs (`*.so*`), CLI flags, errno, and PCI IDs.
  - **In-memory BM25**: English/code-identifier tokenization plus CJK 2-gram segmentation with mtime-validated corpus caching.
  - **Local BGE UDS daemon**: Optional lightweight Node.js ONNX embedding daemon (`Xenova/bge-small-zh-v1.5`) over a Unix domain socket with graceful offline fallback.
- **Lifecycle Telemetry & Staleness Decay**: Local locked atomic JSON (`lifecycle_stats.json`) tracks hits and unused days. Markdown frontmatter (`status: active|stale|archived`, `superseded_by`, `updated_at`) always takes precedence over automated telemetry. `archived` entries are excluded by default; `stale` entries receive mild RRF decay (`0.65` default).
- **Standard Read-Only MCP Server (`kymem mcp`)**: Pure-stdlib JSON-RPC 2.0 over stdio supporting both NDJSON and `Content-Length` framing (`2024-11-05` & `2025-03-26`), exposing strictly read-only tools with workspace confinement.

## Quickstart

Requires Python 3.11+. (Optional: Node.js 18+ if you enable the local BGE semantic embedding daemon.)

```bash
git clone https://github.com/kyrie21z/KyMem.git
cd KyMem
pip install -e .
kymem --version
```

Create `~/.config/kymem/config.toml` (or pass `--config <path>`, or set `KYMEM_CONFIG` / `KYMEM_HOME`):

```toml
[paths]
home = "~/.local/share/kymem"
workspace = "~/.local/share/kymem/workspace"
hooks = "~/.local/share/kymem/hooks"

[recall]
enabled = true
state_dir = "~/.local/share/kymem/state"
top_k = 4
stale_after_days = 45
stale_decay = 0.65
```

Run a quick health check and offline search:

```bash
kymem status
kymem doctor
kymem search "proxy gateway" --lexical-only
kymem stats
```

## CLI Reference

| Command | Purpose |
| --- | --- |
| `kymem status [--json]` | Read-only workspace, hooks, and BGE daemon status. |
| `kymem doctor [--json]` | Read-only environment and privacy boundary diagnostics. |
| `kymem search "<query>" [--top-k N] [--project SLUG] [--lexical-only] [--no-spawn] [--include-archived] [--json]` | Three-channel hybrid recall with RRF/MMR and lifecycle filtering/decay. |
| `kymem stats [--stale-days N] [--top N] [--json]` | Read-only hit telemetry, hottest entries, and active/stale/archived summary. |
| `kymem archive-candidates [--stale-days N] [--format markdown\|json]` | Read-only checklist of stale/long-unused entries for human review or dreaming pipelines. |
| `kymem mcp [--log-file PATH]` | Start the read-only local MCP stdio server (JSON-RPC 2.0). |
| `kymem eval [--offline \| --mode auto\|offline\|hybrid] [--dataset PATH] [--json]` | Run the synthetic bilingual recall benchmark. |
| `kymem hook recall` | Handle `SessionStart` / `PreInvocation` / `UserPromptSubmit` hook JSON on stdin. |
| `kymem rules install [--dry-run] [--json]` | Render and install multi-client instruction files from canonical Markdown sources. |
| `kymem sync [run\|resolve\|baseline\|state]` | Local-only peer Markdown sync and freshness inspection. |
| `kymem handoff <verify-registry\|hash\|validate-candidate\|publish-handoff\|rollback-handoff\|update-state\|lock-exec>` | Atomic handoff validation, publish, and rollback primitives. |
| `kymem install [--dry-run] [--client antigravity\|codex\|all]` | Install client hook wrappers with backup support. |

## Recall Benchmark

Measured on the bundled privacy-clean synthetic bilingual dataset ([eval/benchmark_dataset.json](eval/benchmark_dataset.json): 24 active + 2 retired entries, 48 queries = 36 positive + 12 negative; local Linux x86_64 host with ephemeral local BGE-small-zh-v1.5 daemon):

| Mode | R@1 | R@3 | MRR | False Positives (FP) | Retired Leaks | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy_v1` (substring/token baseline) | 36.1% | 36.1% | 0.3611 | 0 | 0 | 0.40 | 0.80 |
| `offline_hybrid` (BM25 CJK 2-gram + signatures + RRF/MMR) | 94.4% | 94.4% | 0.9444 | 0 | 0 | 1.45 | 2.29 |
| `vector_bge` (BGE UDS semantic only) | 86.1% | 86.1% | 0.8611 | 1 | 0 | 3.46 | 4.46 |
| **`hybrid` (BGE + BM25 + signatures + RRF/MMR)** | **97.2%** | **97.2%** | **0.9722** | **0** | **0** | **3.53** | **4.72** |

Reproduce locally:

```bash
kymem eval --offline   # deterministic zero-dependency gate (also enforced in CI)
kymem eval             # includes live ephemeral BGE daemon when runtime/model are cached
```

## MCP Server Integration (`kymem mcp`)

`kymem mcp` runs over stdio with zero third-party dependencies, automatically matching either NDJSON or `Content-Length` framing and supporting MCP protocol versions `2024-11-05` and `2025-03-26`. All diagnostic logs write exclusively to `stderr` (or `--log-file`) so `stdout` carries only valid JSON-RPC frames.

### Exposed Read-Only Tools

KyMem's MCP server intentionally exposes **no write, edit, or delete tools** so canonical Markdown files remain under explicit human or reviewed-workflow control:

1. `kymem_search(query, top_k?, include_archived?, project?, lexical_only?)` — Hybrid recall with lifecycle decay.
2. `kymem_status()` — Workspace and recall daemon health.
3. `kymem_stats(stale_days?, top?)` — Hit counts, hottest entries, and stale candidates.
4. `kymem_read(id, max_chars?, start_line?, end_line?)` — Safe Markdown snippet reader strictly confined to configured workspace roots (blocks path traversal, symlink escapes, tilde expansion, and non-`.md` files).

### Client Configuration Examples

**Claude Desktop / Cursor / Antigravity / generic MCP JSON (`mcpServers`):**

```json
{
  "mcpServers": {
    "kymem": {
      "command": "kymem",
      "args": ["mcp"]
    }
  }
}
```

Pass an explicit config path if needed:

```json
{
  "mcpServers": {
    "kymem": {
      "command": "kymem",
      "args": ["--config", "~/.config/kymem/config.toml", "mcp"]
    }
  }
}
```

**Codex CLI (`~/.codex/config.toml`):**

```toml
[mcp_servers.kymem]
command = "kymem"
args = ["mcp"]
```

**T3 Code:** register via T3 Code's MCP server manager (`command = "kymem"`, `args = ["mcp"]`).

## Privacy & Security Boundary

- **100% local execution**: KyMem never sends workspace notes, queries, or telemetry to any remote API.
- **No silent source mutations**: Retrieval, `stats`, `archive-candidates`, and all MCP tools are read-only against Markdown sources.
- **Workspace confinement**: `kymem_read` validates canonical resolved paths (`resolve(strict=True)`) against configured workspace roots and allows `.md` files only.
- **Automated repository privacy gate**: `python3 scripts/privacy_check.py` scans for absolute home paths, non-example emails, private IPs, secret tokens, and custom terms (`KYMEM_PRIVACY_EXTRA_TERMS`).

## Development & CI Verification

```bash
pip install -e ".[dev]"
pytest -q
python3 scripts/privacy_check.py
kymem eval --offline
```

GitHub Actions CI (`.github/workflows/ci.yml`) runs across Python 3.11 and 3.12 with all three gates (`pytest`, `scripts/privacy_check.py`, and `kymem eval --offline` asserting `R@1 >= 0.90`, `R@3 >= 0.90`, `FP == 0`, `retired_hits == 0`).

## Roadmap Status

- **Phase 0**: Typed configuration loader, read-only `status`/`doctor` probes, privacy scanner, CI. *(Completed)*
- **Phase 1**: Unified recall, rules installer, local sync, handoff primitives, and CLI consolidation. *(Completed)*
- **Phase 2**: Three-channel hybrid recall (BGE UDS + CJK 2-gram BM25 + verbatim signatures), RRF, MMR, and synthetic evaluation harness. *(Completed)*
- **Phase 3**: Lesson lifecycle telemetry & staleness decay (`stats`, `archive-candidates`, `--include-archived`), zero-dependency read-only MCP stdio server (`kymem mcp`), and CI evaluation gate. *(Completed)*

## 中文简介

KyMem 是一个**纯本地、零重型外部数据库的 Markdown 上下文与混合检索引擎**，面向个人 AI Agent 工作流，Python 3.11+ 运行时零第三方依赖。

- **Markdown 即唯一真源**：笔记、经验教训与参考卡片全部保存在独立本地工作区；命中遥测与缓存单独落在本地状态目录，不污染原 Markdown。
- **三路混合检索（RRF + MMR）**：融合精确 ID/报错签名、中文 2-gram BM25 词法检索与可选本地 BGE UDS 语义向量检索；离线模式即可达到 `R@1=94.4%`、`FP=0`，完整混合模式实测 `R@1=97.2%`、`FP=0`、`P50=3.53ms`。
- **生命周期与自动降权**：本地原子 JSON + 文件锁记录命中遥测，Frontmatter（`status: active/stale/archived`、`superseded_by`、`updated_at`）作为硬真源优先级最高；`archived` 默认不参与在线召回（`--include-archived` 可显式检索），`stale` 自动温和降权（默认 `0.65`），并提供只读 `kymem stats` 与 `kymem archive-candidates`。
- **标准只读 MCP Server (`kymem mcp`)**：纯标准库 JSON-RPC 2.0 stdio 服务，同时兼容 NDJSON 与 `Content-Length` framing，支持 Claude / Cursor / Antigravity / T3 / Codex 即插即用，仅暴露只读工具并严格限制在配置的工作区目录内。

详细架构与分层契约见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## License

MIT. See [LICENSE](LICENSE).
