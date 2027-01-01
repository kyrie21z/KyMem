"""Command-line entrypoint for KyMem."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys

from kymem import __version__
from kymem.config import ConfigError, load_config
from kymem.probe import DoctorReport, StatusReport, collect_status, run_doctor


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

    status_parser = subparsers.add_parser(
        "status",
        help="Show read-only workspace, recall, and hook status.",
    )
    status_parser.add_argument(
        "--config",
        dest="config",
        default=argparse.SUPPRESS,
        help="Path to a KyMem TOML configuration file.",
    )
    status_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit status as JSON.",
    )

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Run read-only environment and privacy boundary diagnostics.",
    )
    doctor_parser.add_argument(
        "--config",
        dest="config",
        default=argparse.SUPPRESS,
        help="Path to a KyMem TOML configuration file.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit diagnostics as JSON.",
    )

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    as_json = bool(getattr(args, "json", False))
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        if as_json:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        else:
            print(f"kymem: config error: {exc}", file=sys.stderr)
        return 2

    if args.command == "status":
        report = collect_status(config)
        if as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(_format_status(report))
        return 0

    if args.command == "doctor":
        report = run_doctor(config)
        if as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(_format_doctor(report))
        return 0 if report.ok else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
