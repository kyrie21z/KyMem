"""Deterministic atomic handoff publish, rollback, and dream-state primitives (migrated from dream_helper.py)."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid
from typing import Any, Iterator

from kymem.config import HandoffConfig

EXIT_OK = 0
EXIT_VALIDATION = 2
EXIT_MISMATCH = 3
EXIT_LOCK_BUSY = 4

_DREAM_META_RE = re.compile(r"\A<!--DREAM_META\s*\n(.*?)\n-->\s*(?:\n|\Z)", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

REQUIRED_REGISTRY_COLUMNS: tuple[str, ...] = (
    "project",
    "environmentId",
    "projectId",
    "cos_thread_id",
    "role_card_path",
    "handoff_path",
    "generation",
    "last_archive_date",
    "enabled",
)
_NON_EMPTY_REGISTRY_COLUMNS: tuple[str, ...] = (
    "project",
    "environmentId",
    "projectId",
    "cos_thread_id",
    "generation",
)


@dataclass(frozen=True, slots=True)
class HandoffResult:
    """Typed command outcome with explicit exit code and JSON payload."""

    exit_code: int
    payload: dict[str, Any]


class _LockBusyError(RuntimeError):
    """Raised when a non-blocking handoff flock cannot be acquired."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resolve_write_target(path: Path) -> Path:
    """Follow symlink to its concrete target so atomic replace preserves the symlink."""
    if path.is_symlink():
        return path.resolve(strict=False)
    return path


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    real_target = _resolve_write_target(path)
    real_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{real_target.name}.", dir=str(real_target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, real_target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


@contextmanager
def _acquire_nonblocking_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise _LockBusyError(f"Lock is busy: {lock_path}") from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def _extract_links(text: str, link_scheme: str) -> set[str]:
    if not link_scheme:
        return set()
    visible = _HTML_COMMENT_RE.sub("", text)
    pattern = re.compile(re.escape(link_scheme) + r"[^\s)>\"`\]']+")
    return {match.group(0).rstrip(".,;:") for match in pattern.finditer(visible)}


def _parse_registry_table(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    headers: list[str] | None = None
    rows: list[dict[str, str]] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if headers is None:
            if all(col in cells for col in REQUIRED_REGISTRY_COLUMNS):
                headers = cells
            continue
        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue
        if len(cells) != len(headers):
            continue
        row = {headers[i]: cells[i].strip("`") for i in range(len(headers))}
        rows.append(row)
    return rows


class HandoffEngine:
    """Atomic handoff publication, rollback, and dream-state coordinator."""

    def __init__(self, config: HandoffConfig) -> None:
        self.config = config

    def hash_file(self, path: Path) -> HandoffResult:
        """Compute SHA-256 and line count of a handoff file (MISSING when absent)."""
        if not path.is_file():
            return HandoffResult(
                EXIT_OK,
                {"ok": True, "path": str(path), "sha256": "MISSING", "lines": 0},
            )
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        body_lines = len(text.rstrip("\n").splitlines()) if text.strip() else 0
        return HandoffResult(
            EXIT_OK,
            {
                "ok": True,
                "path": str(path),
                "sha256": _sha256_bytes(raw),
                "lines": body_lines,
            },
        )

    def verify_registry(
        self,
        *,
        registry_path: Path | None = None,
        project: str | None = None,
        env_id: str | None = None,
        project_id: str | None = None,
        thread_id: str | None = None,
        generation: str | None = None,
    ) -> HandoffResult:
        """Validate registry.md schema and optional project binding invariants."""
        reg_path = registry_path if registry_path is not None else self.config.registry_file
        if not reg_path.is_file():
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "REGISTRY_MISSING", "path": str(reg_path)},
            )

        rows = _parse_registry_table(reg_path)
        if not rows:
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "INVALID_REGISTRY", "path": str(reg_path)},
            )

        for row in rows:
            for req in _NON_EMPTY_REGISTRY_COLUMNS:
                if not row.get(req, "").strip():
                    return HandoffResult(
                        EXIT_VALIDATION,
                        {
                            "ok": False,
                            "code": "INVALID_REGISTRY_ROW",
                            "project": row.get("project", ""),
                            "missing_field": req,
                        },
                    )

        if project is None:
            return HandoffResult(
                EXIT_OK,
                {"ok": True, "path": str(reg_path), "count": len(rows), "projects": [r["project"] for r in rows]},
            )

        matched = next((r for r in rows if r["project"] == project), None)
        if matched is None:
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "PROJECT_NOT_FOUND", "project": project},
            )

        mismatches: list[dict[str, str]] = []
        checks = (
            ("environmentId", env_id),
            ("projectId", project_id),
            ("cos_thread_id", thread_id),
            ("generation", generation),
        )
        for field, expected in checks:
            if expected is not None and matched.get(field) != expected:
                mismatches.append({"field": field, "expected": expected, "actual": matched.get(field, "")})

        if mismatches:
            return HandoffResult(
                EXIT_MISMATCH,
                {
                    "ok": False,
                    "code": "REGISTRY_MISMATCH",
                    "project": project,
                    "mismatches": mismatches,
                },
            )

        return HandoffResult(
            EXIT_OK,
            {
                "ok": True,
                "project": project,
                "enabled": matched.get("enabled", "").lower() == "true",
                "entry": matched,
            },
        )

    def validate_candidate_text(
        self,
        candidate_text: str,
        base_path: Path,
    ) -> tuple[HandoffResult, str, dict[str, Any]]:
        """Validate candidate text against DREAM_META, line budget, base SHA-256, and visible link retention."""
        match = _DREAM_META_RE.match(candidate_text)
        if not match:
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {"ok": False, "code": "INVALID_DREAM_META", "reason": "missing DREAM_META block"},
                ),
                "",
                {},
            )

        try:
            meta = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {"ok": False, "code": "INVALID_DREAM_META", "reason": str(exc)},
                ),
                "",
                {},
            )

        if not isinstance(meta, dict):
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {"ok": False, "code": "INVALID_DREAM_META", "reason": "DREAM_META must be JSON object"},
                ),
                "",
                {},
            )

        body = candidate_text[match.end() :]
        body_lines = body.rstrip("\n").splitlines() if body.strip() else []
        if len(body_lines) > self.config.max_lines:
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {
                        "ok": False,
                        "code": "OVER_BUDGET_SKIP",
                        "lines": len(body_lines),
                        "max_lines": self.config.max_lines,
                    },
                ),
                body,
                meta,
            )

        expected_base_sha = meta.get("base_handoff_sha256")
        if not isinstance(expected_base_sha, str) or not expected_base_sha.strip():
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {"ok": False, "code": "MISSING_BASE_SHA256"},
                ),
                body,
                meta,
            )

        actual_base_sha = (
            _sha256_bytes(base_path.read_bytes()) if base_path.is_file() else "MISSING"
        )
        if expected_base_sha.strip() != actual_base_sha:
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {
                        "ok": False,
                        "code": "HASH_MISMATCH",
                        "expected": expected_base_sha.strip(),
                        "actual": actual_base_sha,
                    },
                ),
                body,
                meta,
            )

        base_text = base_path.read_text(encoding="utf-8", errors="replace") if base_path.is_file() else ""
        base_links = _extract_links(base_text, self.config.link_scheme)
        cand_links = _extract_links(body, self.config.link_scheme)
        dropped = sorted(base_links - cand_links)
        removed_evidence = meta.get("removed_evidence")
        if not isinstance(removed_evidence, dict):
            removed_evidence = {}

        unaccounted = [
            link
            for link in dropped
            if not (isinstance(removed_evidence.get(link), str) and removed_evidence[link].strip())
        ]
        if unaccounted:
            return (
                HandoffResult(
                    EXIT_VALIDATION,
                    {
                        "ok": False,
                        "code": "UNACCOUNTED_LINK_DROP",
                        "dropped": unaccounted,
                    },
                ),
                body,
                meta,
            )

        normalized_body = body.rstrip("\n") + "\n"
        return (
            HandoffResult(
                EXIT_OK,
                {
                    "ok": True,
                    "lines": len(body_lines),
                    "base_sha256": actual_base_sha,
                    "body_sha256": _sha256_bytes(normalized_body.encode("utf-8")),
                    "retained_links": len(cand_links),
                    "accounted_drops": len(dropped),
                },
            ),
            normalized_body,
            meta,
        )

    def validate_candidate(self, candidate_path: Path, base_path: Path) -> HandoffResult:
        """Validate a candidate handoff file on disk against the current base handoff."""
        if not candidate_path.is_file():
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "CANDIDATE_MISSING", "path": str(candidate_path)},
            )
        text = candidate_path.read_text(encoding="utf-8")
        result, _body, _meta = self.validate_candidate_text(text, base_path)
        return result

    def publish_handoff(
        self,
        candidate_path: Path,
        target_path: Path,
        *,
        prev_generation: str | None = None,
        lock_path: Path | None = None,
    ) -> HandoffResult:
        """Atomically validate and publish a candidate handoff under io_lock, keeping .prev backup."""
        if not candidate_path.is_file():
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "CANDIDATE_MISSING", "path": str(candidate_path)},
            )
        candidate_text = candidate_path.read_text(encoding="utf-8")
        resolved_lock = lock_path if lock_path is not None else self.config.io_lock

        try:
            with _acquire_nonblocking_lock(resolved_lock):
                val_res, normalized_body, _meta = self.validate_candidate_text(candidate_text, target_path)
                if val_res.exit_code != EXIT_OK:
                    return val_res

                prev_path = Path(f"{target_path}.prev")
                prev_meta_path = Path(f"{target_path}.prev.meta.json")

                previous_sha = "MISSING"
                if target_path.is_file():
                    prev_bytes = target_path.read_bytes()
                    previous_sha = _sha256_bytes(prev_bytes)
                    _atomic_write_bytes(prev_path, prev_bytes)
                else:
                    prev_path.unlink(missing_ok=True)

                _atomic_write_text(target_path, normalized_body)
                published_sha = _sha256_bytes(normalized_body.encode("utf-8"))
                op_id = uuid.uuid4().hex[:16]

                prev_meta = {
                    "published_sha256": published_sha,
                    "previous_sha256": previous_sha,
                    "previous_generation": prev_generation,
                    "operation_id": op_id,
                }
                _atomic_write_text(prev_meta_path, json.dumps(prev_meta, indent=2) + "\n")

                return HandoffResult(
                    EXIT_OK,
                    {
                        "ok": True,
                        "target": str(target_path),
                        "published_sha256": published_sha,
                        "previous_sha256": previous_sha,
                        "operation_id": op_id,
                    },
                )
        except _LockBusyError as exc:
            return HandoffResult(EXIT_LOCK_BUSY, {"ok": False, "code": "LOCK_BUSY", "reason": str(exc)})

    def rollback_handoff(
        self,
        target_path: Path,
        *,
        expected_sha: str | None = None,
        state_path: Path | None = None,
        project: str | None = None,
        lock_path: Path | None = None,
    ) -> HandoffResult:
        """Roll back a published handoff to .prev after verifying target SHA-256."""
        resolved_lock = lock_path if lock_path is not None else self.config.io_lock
        prev_path = Path(f"{target_path}.prev")
        prev_meta_path = Path(f"{target_path}.prev.meta.json")

        try:
            with _acquire_nonblocking_lock(resolved_lock):
                if not prev_meta_path.is_file():
                    return HandoffResult(
                        EXIT_VALIDATION,
                        {"ok": False, "code": "NO_PREV_BACKUP", "target": str(target_path)},
                    )

                meta = json.loads(prev_meta_path.read_text(encoding="utf-8"))
                check_sha = expected_sha or meta.get("published_sha256")
                current_sha = (
                    _sha256_bytes(target_path.read_bytes()) if target_path.is_file() else "MISSING"
                )
                if not check_sha or current_sha != check_sha:
                    return HandoffResult(
                        EXIT_MISMATCH,
                        {
                            "ok": False,
                            "code": "ROLLBACK_TARGET_MISMATCH",
                            "expected": check_sha,
                            "actual": current_sha,
                        },
                    )

                expected_prev_sha = meta.get("previous_sha256")
                if expected_prev_sha == "MISSING":
                    _resolve_write_target(target_path).unlink(missing_ok=True)
                    prev_path.unlink(missing_ok=True)
                    restored_sha = "MISSING"
                else:
                    if not prev_path.is_file():
                        return HandoffResult(
                            EXIT_VALIDATION,
                            {"ok": False, "code": "NO_PREV_BACKUP", "target": str(target_path)},
                        )
                    prev_bytes = prev_path.read_bytes()
                    actual_prev_sha = _sha256_bytes(prev_bytes)
                    if expected_prev_sha and actual_prev_sha != expected_prev_sha:
                        return HandoffResult(
                            EXIT_MISMATCH,
                            {
                                "ok": False,
                                "code": "ROLLBACK_PREV_MISMATCH",
                                "expected": expected_prev_sha,
                                "actual": actual_prev_sha,
                            },
                        )
                    _atomic_write_bytes(target_path, prev_bytes)
                    restored_sha = actual_prev_sha

                prev_meta_path.unlink(missing_ok=True)

                state_updated = False
                if state_path is not None and project:
                    state_data = (
                        json.loads(state_path.read_text(encoding="utf-8"))
                        if state_path.is_file()
                        else {"schema_version": 1, "projects": {}}
                    )
                    projects = state_data.setdefault("projects", {})
                    entry = projects.setdefault(project, {})
                    if meta.get("previous_generation"):
                        entry["generation"] = meta["previous_generation"]
                    entry["hydration_verified"] = False
                    entry["circuit_broken"] = True
                    _atomic_write_text(state_path, json.dumps(state_data, indent=2, ensure_ascii=False) + "\n")
                    state_updated = True

                return HandoffResult(
                    EXIT_OK,
                    {
                        "ok": True,
                        "target": str(target_path),
                        "restored_sha256": restored_sha,
                        "state_updated": state_updated,
                    },
                )
        except _LockBusyError as exc:
            return HandoffResult(EXIT_LOCK_BUSY, {"ok": False, "code": "LOCK_BUSY", "reason": str(exc)})

    def update_state(
        self,
        state_path: Path,
        project: str,
        patch: dict[str, Any],
        *,
        lock_path: Path | None = None,
    ) -> HandoffResult:
        """Atomically patch a project entry in dream-state.json under io_lock."""
        if not isinstance(patch, dict):
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "INVALID_PATCH", "reason": "patch must be a JSON object"},
            )
        resolved_lock = lock_path if lock_path is not None else self.config.io_lock
        try:
            with _acquire_nonblocking_lock(resolved_lock):
                if state_path.is_file():
                    data = json.loads(state_path.read_text(encoding="utf-8"))
                else:
                    data = {"schema_version": 1, "projects": {}}
                projects = data.setdefault("projects", {})
                entry = projects.setdefault(project, {})
                entry.update(patch)
                _atomic_write_text(state_path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
                return HandoffResult(
                    EXIT_OK,
                    {"ok": True, "state": str(state_path), "project": project, "entry": entry},
                )
        except _LockBusyError as exc:
            return HandoffResult(EXIT_LOCK_BUSY, {"ok": False, "code": "LOCK_BUSY", "reason": str(exc)})

    def lock_exec(
        self,
        cmd: Sequence[str],
        *,
        lock_path: Path | None = None,
    ) -> HandoffResult:
        """Run a subprocess while holding the outer non-blocking run_lock."""
        if not cmd:
            return HandoffResult(
                EXIT_VALIDATION,
                {"ok": False, "code": "EMPTY_COMMAND"},
            )
        resolved_lock = lock_path if lock_path is not None else self.config.run_lock
        try:
            with _acquire_nonblocking_lock(resolved_lock):
                proc = subprocess.run(list(cmd), check=False)
                return HandoffResult(proc.returncode, {"ok": proc.returncode == 0})
        except _LockBusyError as exc:
            return HandoffResult(EXIT_LOCK_BUSY, {"ok": False, "code": "LOCK_BUSY", "reason": str(exc)})
