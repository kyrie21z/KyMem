# KyMem Architecture

KyMem is a local-first Markdown context, hybrid-recall, and read-only MCP engine. Every derived index, cache, telemetry file, and generated adapter is disposable and reproducible from plain Markdown files on disk.

## Layered Architecture

```mermaid
flowchart TB
    CLI["Layer 6: CLI & MCP Control Plane (kymem status / doctor / search / stats / archive-candidates / eval / mcp)"]
    MCP["Layer 5B: Read-Only MCP Stdio Server (JSON-RPC 2.0, NDJSON + Content-Length, Workspace Confinement)"]
    Adapters["Layer 5A: Client Adapters (Rule Synthesis, Hook Wrappers, Sync & Atomic Handoff)"]
    Lifecycle["Layer 4: Lifecycle Telemetry & Staleness Decay (Locked Atomic JSON + Frontmatter Authority)"]
    Recall["Layer 3: Three-Channel Hybrid Recall (Signatures + CJK 2-gram BM25 + Local BGE UDS + RRF + MMR)"]
    Corpus["Layer 2: mtime-Validated Corpus & Frontmatter Cache (Read-Only Markdown Loader)"]
    Truth["Layer 1: Workspace Truth Contract (Plain Markdown Tree, INDEX.md & YAML Frontmatter)"]

    CLI --> MCP
    CLI --> Adapters
    CLI --> Lifecycle
    CLI --> Recall
    MCP --> Recall
    MCP --> Lifecycle
    MCP --> Truth
    Adapters --> Recall
    Adapters --> Truth
    Recall --> Lifecycle
    Recall --> Corpus
    Lifecycle --> Corpus
    Corpus --> Truth
```

## Layer Contracts

| Layer | Modules | Responsibility & Hard Invariants |
| --- | --- | --- |
| **1. Workspace Truth Contract** | External workspace (`lessons/`, `references/`, `projects/`, `user-profile.md`) | Owns canonical Markdown files, `INDEX.md` routing tables, and YAML frontmatter (`status`, `superseded_by`, `deprecated_reason`, `updated_at`). Strictly outside the KyMem repo; never mutated by recall, stats, or MCP tools. |
| **2. Corpus & Frontmatter Cache** | `kymem.recall.corpus`, `kymem.recall.preview` | Loads Markdown documents with mtime/size-validated caching (`hybrid_corpus_cache.json`), stripping frontmatter once to extract both BM25 fields and authoritative lifecycle hints on the hot path. |
| **3. Three-Channel Hybrid Recall** | `kymem.recall.signature`, `lexical`, `bge_client`, `daemon.mjs`, `fusion`, `hook`, `eval` | Overlaps local BGE UDS embedding queries with in-memory signature matching and CJK 2-gram BM25, fuses via weighted RRF (`rrf_k=60`), enforces solo-vector FP gating (`vector_solo_min_score=0.60`), and deduplicates with MMR. Gracefully falls back to offline BM25+signature when BGE is unavailable. |
| **4. Lifecycle & Staleness Decay** | `kymem.recall.lifecycle`, `kymem.recall.state` | Tracks per-entry hits and unused days in a local atomic JSON store (`lifecycle_stats.json`) protected by `fcntl.flock` and reserved from session-state pruning. Frontmatter `status` / `superseded_by` / `updated_at` and `## Retired` sections override automated telemetry. `archived` items are excluded by default (`--include-archived` opts in); `stale` items pass pre-decay `min_score` gating then receive configurable `stale_decay` (`0.65`). |
| **5A. Client Adapters, Sync & Handoff** | `kymem.rules`, `kymem.install`, `kymem.sync`, `kymem.handoff` | Synthesizes deterministic client instruction files, installs hook wrappers with backups, checks local sync freshness, and provides atomic handoff publish/rollback primitives. |
| **5B. Read-Only MCP Stdio Server** | `kymem.mcp.server` | Pure-stdlib JSON-RPC 2.0 server over stdio supporting NDJSON and `Content-Length` framing and MCP `2024-11-05` / `2025-03-26`. Redirects stray Python stdout to stderr, logs exclusively to stderr or `--log-file`, and confines `kymem_read` to resolved `.md` files inside configured workspace roots. |
| **6. CLI Control Plane** | `kymem.cli`, `kymem.config`, `kymem.probe` | Validates TOML/env/CLI configuration at boundaries (`ConfigError`) and exposes human-readable and `--json` commands. |

## Security & Boundary Invariants

1. **Zero external runtime dependencies**: Core Python package relies solely on the Python 3.11+ standard library (`tomllib`, `fcntl`, `json`, `socket`, `pathlib`).
2. **Strict read-only MCP boundary**: Only `kymem_search`, `kymem_status`, `kymem_stats`, and `kymem_read` are registered, all marked `readOnlyHint: true` and `destructiveHint: false`.
3. **Path traversal & symlink protection**: `kymem_read` rejects null bytes, tilde paths, non-`.md` files, and any lexical or symlink-resolved path (`resolve(strict=True)`) outside configured workspace/knowledge directories.
4. **Clean stdio framing**: `run_mcp_stdio` binds the raw stdout binary stream exclusively to JSON-RPC frame output and routes Python `sys.stdout` plus diagnostic logs to `stderr` (or `--log-file`).
5. **Privacy hygiene**: `scripts/privacy_check.py` blocks personal home paths, non-example email addresses, private network IPs, and secret tokens in CI.

## Phase Delivery History

- **Phase 0**: Package skeleton, typed configuration loader, read-only `status`/`doctor` probes, privacy scanner, CI.
- **Phase 1**: Unified recall hooks, multi-client rule synthesis, local sync diagnostics, atomic handoff engine, and unified `kymem` CLI.
- **Phase 2**: Modular three-channel hybrid recall (BGE UDS + CJK 2-gram BM25 + verbatim signatures), RRF fusion, MMR deduplication, solo-vector FP gating, and synthetic bilingual evaluation harness (`kymem eval`).
- **Phase 3**:
  - **3A (Lifecycle & Staleness)**: Locked atomic hit telemetry (`lifecycle_stats.json`), authoritative frontmatter status parsing, pre-decay gating + RRF staleness decay, default archive exclusion with `--include-archived`, and read-only `kymem stats` / `kymem archive-candidates`.
  - **3B (MCP Server & OSS Readiness)**: Zero-dependency read-only MCP stdio server (`kymem mcp`), updated architecture/quickstart documentation, and CI `kymem eval --offline` regression gate.

## Explicit Non-Goals

- **No external vector database servers**: KyMem does not require Qdrant, Milvus, Chroma, Postgres/pgvector, or Docker Compose stacks.
- **No cloud-hosted memory backend**: Personal context stays on the local filesystem.
- **No silent Markdown mutation**: Neither recall, lifecycle statistics, archive candidate reporting, nor MCP tools modify original Markdown files.
- **No private data in the product repository**: Personal profiles, host paths, credentials, and private project identifiers stay strictly outside this repository.
