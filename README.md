# KyMem

Local-first Markdown context and hybrid-recall engine for personal AI agents.

KyMem keeps plain Markdown files on disk as the sole source of truth. Instead of running a heavy external vector-database server, it pairs local Markdown workspaces with lexical search, a lightweight local BGE Unix-socket recall daemon, multi-client rule adapters, and offline consolidation.

## Core Design

- **Markdown-First Truth**: Canonical notes, lessons, and project pointers live as version-controlled Markdown files outside the KyMem source tree.
- **Zero External Database Servers**: No Docker stack, managed vector database, or cloud sync daemon is required.
- **BGE + Lexical Hybrid Recall**: Combines fast local lexical search (ripgrep) with a local BGE embedding daemon over a Unix domain socket and reciprocal rank fusion (RRF).
- **Multi-Client Rule and Hook Adapters**: Synthesizes client-specific instruction files and lifecycle hooks from one canonical source, with an optional Node/TypeScript sub-module boundary reserved for JS-native client runtimes.
- **Offline Dreaming Evolution**: Keeps the main agent loop lean by deferring deduplication, decay scoring, and archival to an offline consolidation pass with schema and privacy checks before atomic publish.

## Quickstart

Requires Python 3.11 or newer. Phase 0 uses only the Python standard library at runtime.

```bash
git clone https://github.com/kyrie21z/KyMem.git
cd KyMem
pip install -e .
```

Optional configuration at `~/.config/kymem/config.toml` (or point `KYMEM_CONFIG` to a custom file, or override the data root with `KYMEM_HOME`):

```toml
[paths]
home = "~/.local/share/kymem"
workspace = "~/.local/share/kymem/workspace"
hooks = "~/.local/share/kymem/hooks"

[recall]
socket = "~/.local/share/kymem/recall/bge.sock"
index = "~/.local/share/kymem/recall/index.bin"
daemon_bin = "~/.local/share/kymem/bin/bge-recall-daemon"
```

Run the CLI commands:

```bash
kymem --version
kymem status [--json]
kymem doctor [--json]
kymem search "<query>" [--lexical-only] [--json]
kymem rules install [--dry-run] [--json]
kymem sync [run|resolve|baseline|state]
kymem handoff <verify-registry|hash|validate-candidate|publish-handoff|rollback-handoff|update-state|lock-exec>
kymem install [--dry-run] [--client antigravity|codex|all]
```

## Development and Verification

```bash
pip install -e ".[dev]"
pytest
python3 scripts/privacy_check.py
```

`scripts/privacy_check.py` scans the repository for absolute home paths, non-example email addresses, private network IPs, secret tokens, and optional extra terms via `KYMEM_PRIVACY_EXTRA_TERMS`.

## Roadmap

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the layered contracts and full phase plan.

- **Phase 0 (Current)**: Repository skeleton, typed configuration loader, read-only `status` and `doctor` probes, privacy scanner, and CI.
- **Phase 1**: Local hybrid recall (`kymem recall`) combining lexical search and the BGE UDS daemon.
- **Phase 2**: Multi-client rule synthesis and lifecycle hook adapters (`kymem adapter`).
- **Phase 3**: Offline dreaming consolidation, freshness decay, and atomic publish (`kymem dream`).

## 中文简介

KyMem 是一个**本地优先的 Markdown 上下文与混合检索引擎**，面向个人 AI Agent 工作流，不依赖任何重型外部向量数据库服务。

- **Markdown 即唯一真相**：核心笔记、经验教训与项目路由全部以纯文本 Markdown 保存在本地独立工作区，可自由使用 Git 管理。
- **零外部数据库服务**：无需 Docker、托管向量库或常驻云端记忆服务，Phase 0 运行时零第三方依赖。
- **BGE + 词法混合检索**：将本地 `ripgrep` 词法检索与轻量本地 BGE Unix Socket 守护进程结合，通过 RRF 融合排序。
- **多客户端规则与 Hook 适配**：从统一规范生成各客户端规则与生命周期钩子，并为 Node/TS 原生运行时预留可选子模块边界。
- **离线整理（Offline Dreaming）**：主对话只做轻量化记录，去重、衰减分级与归档统一放在离线阶段，通过结构与隐私校验后原子发布。

快速检查当前环境状态：

```bash
pip install -e .
kymem status
kymem doctor
```

详细架构分层与 Phase 0-3 里程碑见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## License

MIT. See [LICENSE](LICENSE).
