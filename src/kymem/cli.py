"""Command-line entrypoint for KyMem."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

from kymem import __version__
from kymem.config import ConfigError, KyMemConfig, load_config
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kymem.install import InstallReport
    from kymem.probe import DoctorReport, StatusReport
    from kymem.recall import SearchResponse


def _add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        dest="config",
        default=argparse.SUPPRESS,
        help="Path to a KyMem TOML configuration file.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kymem",
        description="Local-first Markdown context & hybrid-recall engine.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--config",
        dest="config",
        default=None,
        help="Path to a KyMem TOML configuration file.",
    )

    subparsers = parser.add_subparsers(dest="command")

    # status
    status_parser = subparsers.add_parser(
        "status",
        help="Show read-only workspace, recall, and hook status.",
    )
    _add_config_option(status_parser)
    status_parser.add_argument("--json", action="store_true", help="Emit status as JSON.")

    # doctor
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Run read-only environment and privacy boundary diagnostics.",
    )
    _add_config_option(doctor_parser)
    doctor_parser.add_argument("--json", action="store_true", help="Emit diagnostics as JSON.")

    # search
    search_parser = subparsers.add_parser(
        "search",
        help="Search local knowledge using BGE semantic recall with lexical fallback.",
    )
    _add_config_option(search_parser)
    search_parser.add_argument("query", help="Query string to search.")
    search_parser.add_argument("--project", default=None, help="Optional project slug for boost.")
    search_parser.add_argument("--top-k", type=int, default=None, help="Maximum hits to return.")
    search_parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Bypass the BGE daemon and run lexical INDEX search only.",
    )
    search_parser.add_argument(
        "--no-spawn",
        action="store_true",
        help="Do not auto-start the BGE daemon if stopped.",
    )
    search_parser.add_argument(
        "--include-archived",
        action="store_true",
        help="Include archived/retired knowledge entries in search results.",
    )
    search_parser.add_argument("--json", action="store_true", help="Emit search hits as JSON.")

    # stats
    stats_parser = subparsers.add_parser(
        "stats",
        help="Show read-only hit telemetry and active/stale/archived lifecycle summary.",
    )
    _add_config_option(stats_parser)
    stats_parser.add_argument(
        "--stale-days",
        type=int,
        default=None,
        help="Override the unused-days threshold for stale classification.",
    )
    stats_parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Maximum number of hottest entries to display (default: 10).",
    )
    stats_parser.add_argument("--json", action="store_true", help="Emit stats as JSON.")

    # archive-candidates
    archive_parser = subparsers.add_parser(
        "archive-candidates",
        help="List read-only archival candidates for human review or dreaming pipelines.",
    )
    _add_config_option(archive_parser)
    archive_parser.add_argument(
        "--stale-days",
        type=int,
        default=None,
        help="Override the unused-days threshold for archival candidacy.",
    )
    archive_parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format: markdown (default) or json.",
    )

    # mcp
    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Run the read-only local MCP stdio server (JSON-RPC 2.0).",
    )
    _add_config_option(mcp_parser)
    mcp_parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path for MCP diagnostics (defaults to stderr; never stdout).",
    )

    # eval
    eval_parser = subparsers.add_parser(
        "eval",
        help="Run the standardized offline/hybrid recall evaluation benchmark.",
    )
    _add_config_option(eval_parser)
    eval_parser.add_argument(
        "--dataset",
        default=None,
        help="Optional path to a benchmark JSON dataset (defaults to bundled eval/benchmark_dataset.json).",
    )
    eval_parser.add_argument(
        "--mode",
        choices=("auto", "offline", "hybrid"),
        default="auto",
        help="Evaluation mode: auto (default), offline (zero BGE), or hybrid (require live BGE).",
    )
    eval_parser.add_argument(
        "--offline",
        action="store_true",
        help="Shortcut for --mode offline.",
    )
    eval_parser.add_argument("--json", action="store_true", help="Emit eval report as JSON.")

    # hook
    hook_parser = subparsers.add_parser(
        "hook",
        help="Run client lifecycle hook handlers over stdin/stdout JSON.",
    )
    _add_config_option(hook_parser)
    hook_sub = hook_parser.add_subparsers(dest="hook_command")
    hook_recall = hook_sub.add_parser(
        "recall",
        help="Handle SessionStart / PreInvocation / UserPromptSubmit hook JSON on stdin.",
    )
    _add_config_option(hook_recall)

    # rules
    rules_parser = subparsers.add_parser(
        "rules",
        help="Render and distribute canonical agent rules to configured clients.",
    )
    _add_config_option(rules_parser)
    rules_sub = rules_parser.add_subparsers(dest="rules_command")
    rules_install = rules_sub.add_parser("install", help="Install/refresh client rule files.")
    _add_config_option(rules_install)
    rules_install.add_argument("--dry-run", action="store_true", help="Preview changes without writing.")
    rules_install.add_argument("--json", action="store_true", help="Emit JSON output.")

    # sync
    sync_parser = subparsers.add_parser(
        "sync",
        help="Synchronize local Markdown lessons with git publisher or inspect freshness.",
    )
    _add_config_option(sync_parser)
    sync_parser.add_argument("--dry-run", action="store_true", help="Preview sync actions.")
    sync_parser.add_argument("--no-fetch", action="store_true", help="Skip git fetch.")
    sync_parser.add_argument("--no-push", action="store_true", help="Skip git push.")
    sync_sub = sync_parser.add_subparsers(dest="sync_command")

    sync_run = sync_sub.add_parser("run", help="Run a peer reconciliation cycle.")
    _add_config_option(sync_run)
    sync_run.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help="Preview sync actions.")
    sync_run.add_argument("--no-fetch", action="store_true", default=argparse.SUPPRESS, help="Skip git fetch.")
    sync_run.add_argument("--no-push", action="store_true", default=argparse.SUPPRESS, help="Skip git push.")

    sync_resolve = sync_sub.add_parser("resolve", help="Resolve a conflicted document.")
    _add_config_option(sync_resolve)
    sync_resolve.add_argument("key", help="Document key (e.g. lessons:L-20260101-example).")
    sync_resolve.add_argument("--keep", required=True, choices=("repo", "git"))
    sync_resolve.add_argument("--no-push", action="store_true", default=argparse.SUPPRESS, help="Skip git push.")

    sync_base = sync_sub.add_parser("baseline", help="Record baseline hashes from one peer.")
    _add_config_option(sync_base)
    sync_base.add_argument("--from", dest="source", required=True, choices=("repo", "git"))

    sync_state = sync_sub.add_parser("state", help="Inspect current pointers and local freshness.")
    _add_config_option(sync_state)
    sync_state.add_argument("--root", type=Path, default=None, help="Optional project root override.")
    sync_state.add_argument("--limit", type=int, default=5, help="Max recent records to show.")
    sync_state.add_argument("--json", action="store_true", help="Emit JSON output.")
    sync_state.add_argument("--check", action="store_true", help="Run freshness gate (exit 0/1).")

    # handoff
    handoff_parser = subparsers.add_parser(
        "handoff",
        help="Atomic handoff publication, rollback, registry check, and dream-state updates.",
    )
    _add_config_option(handoff_parser)
    handoff_sub = handoff_parser.add_subparsers(dest="handoff_command")

    hf_verify = handoff_sub.add_parser("verify-registry", help="Verify registry.md schema/binding.")
    _add_config_option(hf_verify)
    hf_verify.add_argument("--registry", type=Path, default=None)
    hf_verify.add_argument("--project", default=None)
    hf_verify.add_argument("--env-id", default=None)
    hf_verify.add_argument("--project-id", default=None)
    hf_verify.add_argument("--thread-id", default=None)
    hf_verify.add_argument("--generation", default=None)

    hf_hash = handoff_sub.add_parser("hash", help="Compute SHA-256 and line count of a file.")
    _add_config_option(hf_hash)
    hf_hash.add_argument("--file", type=Path, required=True)

    hf_val = handoff_sub.add_parser("validate-candidate", help="Validate candidate handoff.")
    _add_config_option(hf_val)
    hf_val.add_argument("--candidate", type=Path, required=True)
    hf_val.add_argument("--base", type=Path, required=True)

    hf_pub = handoff_sub.add_parser("publish-handoff", help="Atomically publish validated handoff.")
    _add_config_option(hf_pub)
    hf_pub.add_argument("--candidate", type=Path, required=True)
    hf_pub.add_argument("--target", type=Path, required=True)
    hf_pub.add_argument("--prev-generation", default=None)
    hf_pub.add_argument("--lock", type=Path, default=None)

    hf_rb = handoff_sub.add_parser("rollback-handoff", help="Roll back handoff to .prev backup.")
    _add_config_option(hf_rb)
    hf_rb.add_argument("--target", type=Path, required=True)
    hf_rb.add_argument("--expected-sha", default=None)
    hf_rb.add_argument("--state", type=Path, default=None)
    hf_rb.add_argument("--project", default=None)
    hf_rb.add_argument("--lock", type=Path, default=None)

    hf_state = handoff_sub.add_parser("update-state", help="Atomically patch dream-state.json.")
    _add_config_option(hf_state)
    hf_state.add_argument("--state", type=Path, required=True)
    hf_state.add_argument("--project", required=True)
    hf_state.add_argument("--patch-json", required=True)
    hf_state.add_argument("--lock", type=Path, default=None)

    hf_lock = handoff_sub.add_parser("lock-exec", help="Execute a command under handoff run_lock.")
    _add_config_option(hf_lock)
    hf_lock.add_argument("--lock", type=Path, default=None)
    hf_lock.add_argument("cmd", nargs=argparse.REMAINDER)

    # install
    install_parser = subparsers.add_parser(
        "install",
        help="Install thin client hook shims pointing to KyMem (with backups and dry-run).",
    )
    _add_config_option(install_parser)
    install_parser.add_argument("--dry-run", action="store_true", help="Preview shim changes only.")
    install_parser.add_argument(
        "--client",
        choices=("antigravity", "codex", "all"),
        default="antigravity",
        help="Target client to install shims for.",
    )
    install_parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Override target hooks directory.",
    )
    install_parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Override backup directory for replaced non-managed files.",
    )
    install_parser.add_argument(
        "--compat-alias",
        dest="compat_aliases",
        action="append",
        default=[],
        help="Optional compatibility hook filename to also forward to KyMem.",
    )
    install_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def _format_status(report: StatusReport) -> str:
    ws = report.workspace
    recall = report.recall
    rows = [
        ("Version", report.version),
        ("Config", f"{report.config_path} ({'found' if report.config_exists else 'default'})"),
        ("Home", report.home),
        (
            "Workspace",
            f"{ws.path} ({'exists' if ws.exists else 'missing'}; "
            f"md={ws.markdown_files}, files={ws.total_files}, bytes={ws.total_bytes})",
        ),
        ("Hooks", f"{report.hooks_dir} ({'exists' if report.hooks_dir_exists else 'missing'})"),
        ("Recall Socket", f"{recall.socket_path} ({recall.daemon_state})"),
        (
            "Recall Index",
            f"{recall.index_path} ({f'{recall.index_bytes} bytes' if recall.index_exists else 'missing'})",
        ),
        (
            "Recall Daemon",
            f"{recall.daemon_bin} ({'exists' if recall.daemon_bin_exists else 'missing'})"
            if recall.daemon_bin is not None
            else "not configured",
        ),
    ]
    width = max(len(label) for label, _ in rows)
    return "\n".join(f"{label:<{width}}  {value}" for label, value in rows)


def _format_doctor(report: DoctorReport) -> str:
    lines: list[str] = []
    name_width = max(len(check.name) for check in report.checks)
    for check in report.checks:
        tag = check.status.upper()
        lines.append(f"[{tag:<4}] {check.name:<{name_width}}  {check.message}")
        if check.hint:
            lines.append(f"       {'':<{name_width}}  hint: {check.hint}")
    summary = "OK" if report.ok else "FAILED"
    lines.append(f"\nDoctor result: {summary}")
    return "\n".join(lines)


def _format_search(resp: SearchResponse) -> str:
    header = f"Search ({resp.backend}, {resp.latency_ms:.2f}ms) — {len(resp.hits)} hit(s)"
    if not resp.hits:
        return header
    lines = [header]
    for hit in resp.hits:
        conf = " [high]" if hit.high_confidence else ""
        lines.append(f"- [{hit.tag}]{conf} {hit.entry_id}: {hit.title} -> `{hit.target}`")
        if hit.snippet:
            lines.append(f"  > {hit.snippet}")
    return "\n".join(lines)


def _format_install(report: InstallReport) -> str:
    mode = "DRY-RUN" if report.dry_run else "APPLIED"
    lines = [f"KyMem install ({report.client}, {mode}):"]
    for item in report.actions:
        bk = f" (backup: {item.backup_path})" if item.backup_path else ""
        lines.append(f"- [{item.action:<9}] {item.path} -> {item.target}{bk}")
    return "\n".join(lines)


def _handle_sync(args: argparse.Namespace, config: KyMemConfig) -> int:
    from kymem.sync import (
        PeerSyncEngine,
        SyncError,
        check_freshness,
        collect_current_state,
        format_current_state_markdown,
    )

    sub = getattr(args, "sync_command", None) or "run"
    if sub == "state":
        if args.check:
            report = check_freshness(config, root=args.root)
            print(json.dumps(report.to_dict(), ensure_ascii=False))
            return 0 if report.ok else 1
        snapshot = collect_current_state(config, root=args.root, limit=args.limit)
        if args.json:
            print(json.dumps(snapshot, indent=2, ensure_ascii=False))
        else:
            print(format_current_state_markdown(snapshot), end="")
        return 0

    engine = PeerSyncEngine(config)
    try:
        if sub == "run":
            code, payload = engine.run(
                dry_run=bool(getattr(args, "dry_run", False)),
                fetch=not bool(getattr(args, "no_fetch", False)),
                push=not bool(getattr(args, "no_push", False)),
            )
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return code
        if sub == "resolve":
            code, payload = engine.resolve(
                args.key,
                keep=args.keep,
                push=not bool(args.no_push),
            )
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return code
        if sub == "baseline":
            payload = engine.baseline(source=args.source)
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0
    except SyncError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


def _handle_handoff(args: argparse.Namespace, config: KyMemConfig) -> int:
    from kymem.handoff import EXIT_VALIDATION, HandoffEngine

    sub = getattr(args, "handoff_command", None)
    engine = HandoffEngine(config.handoff)
    if sub == "verify-registry":
        res = engine.verify_registry(
            registry_path=args.registry,
            project=args.project,
            env_id=args.env_id,
            project_id=args.project_id,
            thread_id=args.thread_id,
            generation=args.generation,
        )
    elif sub == "hash":
        res = engine.hash_file(args.file)
    elif sub == "validate-candidate":
        res = engine.validate_candidate(args.candidate, args.base)
    elif sub == "publish-handoff":
        res = engine.publish_handoff(
            args.candidate,
            args.target,
            prev_generation=args.prev_generation,
            lock_path=args.lock,
        )
    elif sub == "rollback-handoff":
        res = engine.rollback_handoff(
            args.target,
            expected_sha=args.expected_sha,
            state_path=args.state,
            project=args.project,
            lock_path=args.lock,
        )
    elif sub == "update-state":
        try:
            patch: Any = json.loads(args.patch_json)
        except json.JSONDecodeError as exc:
            print(json.dumps({"ok": False, "code": "INVALID_PATCH_JSON", "reason": str(exc)}))
            return EXIT_VALIDATION
        res = engine.update_state(args.state, args.project, patch, lock_path=args.lock)
    elif sub == "lock-exec":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        res = engine.lock_exec(cmd, lock_path=args.lock)
        if res.payload.get("code") == "LOCK_BUSY" or res.payload.get("code") == "EMPTY_COMMAND":
            print(json.dumps(res.payload, ensure_ascii=False))
        return res.exit_code
    else:
        print(json.dumps({"ok": False, "code": "MISSING_SUBCOMMAND"}))
        return EXIT_VALIDATION

    print(json.dumps(res.payload, ensure_ascii=False))
    return res.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "hook" and getattr(args, "hook_command", None) == "recall":
        from kymem.recall.hook import run_hook_stdin

        return run_hook_stdin(config_path=args.config)

    as_json = bool(getattr(args, "json", False))
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        if as_json:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
        else:
            print(f"kymem: {exc}", file=sys.stderr)
        return 2

    if args.command == "status":
        from kymem.probe import collect_status

        report = collect_status(config)
        if as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(_format_status(report))
        return 0

    if args.command == "doctor":
        from kymem.probe import run_doctor

        report = run_doctor(config)
        if as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(_format_doctor(report))
        return 0 if report.ok else 1

    if args.command == "search":
        from kymem.recall.hook import RecallEngine

        engine = RecallEngine(config)
        resp = engine.search(
            args.query,
            project_slug=args.project,
            top_k=args.top_k,
            lexical_only=bool(args.lexical_only),
            allow_spawn=not bool(args.no_spawn),
            include_archived=bool(args.include_archived),
        )
        if as_json:
            print(json.dumps(resp.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(_format_search(resp))
        return 0

    if args.command == "stats":
        from kymem.recall.lifecycle import collect_lifecycle_stats, format_stats_report

        if args.stale_days is not None and args.stale_days < 1:
            msg = "--stale-days must be >= 1"
            if as_json:
                print(json.dumps({"error": msg}), file=sys.stderr)
            else:
                print(f"kymem stats: {msg}", file=sys.stderr)
            return 2
        if args.top < 1:
            msg = "--top must be >= 1"
            if as_json:
                print(json.dumps({"error": msg}), file=sys.stderr)
            else:
                print(f"kymem stats: {msg}", file=sys.stderr)
            return 2

        report = collect_lifecycle_stats(
            config,
            stale_days=args.stale_days,
            top_n=args.top,
        )
        if as_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(format_stats_report(report))
        return 0

    if args.command == "archive-candidates":
        from kymem.recall.lifecycle import (
            collect_archive_candidates,
            format_archive_candidates_markdown,
        )

        if args.stale_days is not None and args.stale_days < 1:
            msg = "--stale-days must be >= 1"
            if args.format == "json":
                print(json.dumps({"error": msg}), file=sys.stderr)
            else:
                print(f"kymem archive-candidates: {msg}", file=sys.stderr)
            return 2

        report = collect_archive_candidates(
            config,
            stale_days=args.stale_days,
        )
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(
                format_archive_candidates_markdown(
                    report,
                    workspace_dir=config.workspace_dir,
                )
            )
        return 0

    if args.command == "mcp":
        from kymem.mcp import run_mcp_stdio

        log_path = Path(args.log_file).expanduser() if args.log_file else None
        return run_mcp_stdio(config, log_file=log_path)

    if args.command == "eval":
        from kymem.recall.eval import format_eval_report, run_eval

        eval_mode = "offline" if bool(args.offline) else args.mode
        try:
            report = run_eval(
                config,
                dataset_path=args.dataset,
                mode=eval_mode,
            )
        except (FileNotFoundError, ValueError) as exc:
            if as_json:
                print(json.dumps({"error": str(exc)}), file=sys.stderr)
            else:
                print(f"kymem eval: {exc}", file=sys.stderr)
            return 2

        if eval_mode == "hybrid" and not report.bge_available:
            if as_json:
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(format_eval_report(report))
                print(f"\nkymem eval: hybrid mode unavailable ({report.bge_note})", file=sys.stderr)
            return 1

        if as_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(format_eval_report(report))
        return 0

    if args.command == "hook":
        parser.parse_args(["hook", "--help"])
        return 0

    if args.command == "rules":
        if getattr(args, "rules_command", None) == "install":
            from kymem.rules import install_rules

            try:
                report = install_rules(config.rules, dry_run=bool(args.dry_run))
            except ValueError as exc:
                if as_json:
                    print(json.dumps({"error": str(exc)}), file=sys.stderr)
                else:
                    print(f"kymem rules: {exc}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            else:
                mode = "DRY-RUN" if report.dry_run else "APPLIED"
                print(
                    f"Rules install ({mode}): {len(report.changed)} changed, "
                    f"{report.managed_files} managed, {report.symlinks} symlinks"
                )
            return 0
        parser.parse_args(["rules", "--help"])
        return 0

    if args.command == "sync":
        return _handle_sync(args, config)

    if args.command == "handoff":
        return _handle_handoff(args, config)

    if args.command == "install":
        from kymem.install import install_client_hooks

        report = install_client_hooks(
            config,
            client=args.client,
            target_dir=args.target_dir,
            backup_dir=args.backup_dir,
            compat_aliases=tuple(args.compat_aliases),
            dry_run=bool(args.dry_run),
        )
        if as_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(_format_install(report))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
