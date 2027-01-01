# KyMem Architecture

KyMem is a local-first Markdown context and hybrid-recall engine. Every derived index, socket state, and generated adapter is disposable and reproducible from plain Markdown files on disk.

## Layered Architecture

```mermaid
flowchart TB
    CLI["Layer 6: CLI Control Plane (kymem status / doctor / recall / dream / adapter)"]
    Adapters["Layer 5: Client Adapters (Rule Synthesis & Lifecycle Hooks; optional Node/TS runtime boundary)"]
    Dreaming["Layer 4: Offline Dreaming & Atomic Publish (Consolidation, Validation, Atomic Swap & Rollback)"]
    Lifecycle["Layer 3: Context Lifecycle & Decay (Hot-Path Capture, Freshness Scoring, Demotion/Archival)"]
    Recall["Layer 2: Hybrid Recall Engine (Local BGE UDS Daemon + Lexical/ripgrep + RRF Fusion)"]
    Truth["Layer 1: Workspace Truth Contract (Markdown-First Canonical Tree, Index & Frontmatter Invariants)"]

    CLI --> Adapters
    CLI --> Dreaming
    CLI --> Recall
    CLI --> Truth
    Adapters --> Lifecycle
    Adapters --> Truth
    Dreaming --> Lifecycle
    Dreaming --> Truth
    Lifecycle --> Truth
    Recall --> Truth
```

## Layer Contracts

| Layer | Responsibility | Hard Invariants |
| --- | --- | --- |
| **1. Workspace Truth Contract** | Owns the canonical Markdown directory tree, routing indexes, and frontmatter metadata. | Private workspaces live strictly outside the KyMem source tree. Derived artifacts never overwrite source originals. |
| **2. Hybrid Recall Engine** | Serves fast local retrieval by fusing lexical search (`ripgrep`) with a local BGE embedding daemon over a Unix domain socket via RRF. | Read-only against Markdown files. Graceful fallback to lexical search when the UDS daemon or binary index is unavailable. |
| **3. Context Lifecycle & Decay** | Captures concise hot-path updates, scores freshness/access signals, and marks stale entries for demotion or archival. | Bounded single-step hot-path writes; no heavy reorganization inside live agent turns. |
| **4. Offline Dreaming & Atomic Publish** | Runs periodic offline deduplication, summary compaction, schema validation, and privacy checks before publishing updated views. | Every publish validates schema and privacy gates first, writes to a staging path, and swaps atomically with rollback on failure. |
| **5. Client Adapters** | Compiles canonical rules and lifecycle hooks for multiple AI coding clients. Reserves an isolated optional Node/TS sub-module boundary where JS-native hooks are required. | Core Python control plane stays independent of Node/TS. Generated adapter files are deterministic and marked as generated. |
| **6. CLI Control Plane** | Exposes stable human-readable and `--json` commands (`status`, `doctor`, and planned `recall`, `dream`, `adapter`). | Boundary validation lives at CLI/config entrypoints; internal probes operate on typed domain objects and remain read-only where promised. |

## Phase Milestones

### Phase 0: Product Skeleton and Read-Only Probes (Current)

- Standard `src/` Python package (`kymem`) with zero runtime dependencies (Python 3.11+ stdlib only).
- Typed configuration loader (`tomllib`, XDG/env/CLI precedence, strict boundary validation).
- Read-only `kymem status` and `kymem doctor` commands with human-readable and `--json` output, including non-destructive Unix socket probing and privacy boundary checks.
- Standalone repository privacy scanner (`scripts/privacy_check.py`), pytest suite, and GitHub Actions CI.

### Phase 1: Hybrid Recall Engine

- Local lexical search adapter (`rg`) and BGE Unix-socket client protocol.
- Reciprocal Rank Fusion (RRF) ranking with deterministic tie-breaking and source line citations.
- `kymem recall` CLI command and incremental index rebuild command.

### Phase 2: Client Adapters and Lifecycle Hooks

- Declarative rule synthesis from canonical Markdown sources to target client formats.
- Hook installation, drift detection, and optional Node/TS runtime adapter boundary.
- `kymem adapter status|sync|verify` commands.

### Phase 3: Offline Dreaming and Lifecycle Decay

- Freshness scoring, demotion candidates, and offline consolidation proposals.
- Pre-publish schema, link, and privacy gate with atomic staging swap and rollback journal.
- `kymem dream plan|apply|rollback` commands.

## Explicit Non-Goals

- **No external vector database servers**: KyMem does not require Qdrant, Milvus, Chroma, Postgres/pgvector, or Docker Compose stacks.
- **No cloud-hosted memory backend**: Personal context stays local on the user's machine; synchronization is delegated to the user's own Git or encrypted storage setup.
- **No silent mutation during inspection**: `kymem status` and `kymem doctor` never create directories, write files, or start background daemons.
- **No private data in the product repository**: Personal profiles, host paths, credentials, and private project names remain strictly outside the KyMem repository.
