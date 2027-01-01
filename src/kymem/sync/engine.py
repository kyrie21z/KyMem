"""Two-peer Markdown synchronization engine (local workspace <-> git publisher repo)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

from kymem.config import KyMemConfig
from kymem.sync.model import decide_peer_action
from kymem.sync.privacy import parse_frontmatter, publication_issues, redact_machine_paths

_SKIP_FILES = frozenset({"INDEX.md", "README.md", "TEMPLATE.md"})
_LESSON_FILE_RE = re.compile(r"^L-\d{8}-[a-z0-9-]+\.md$")


class SyncError(RuntimeError):
    """Raised when sync configuration, git preflight, or safety checks fail."""


@dataclass(slots=True)
class _ObservedDoc:
    doc_id: str
    path: Path
    raw_bytes: bytes
    sha256: str
    text: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _run_git(repo: Path, args: list[str], *, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SyncError(f"git {' '.join(args)} failed in {repo}: {exc}") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise SyncError(f"git {' '.join(args)} exited {proc.returncode} in {repo}: {detail}")
    return proc


def _is_git_repo(path: Path) -> bool:
    if not path.is_dir():
        return False
    proc = _run_git(path, ["rev-parse", "--is-inside-work-tree"], check=False)
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def _observe_lessons_dir(directory: Path) -> tuple[dict[str, _ObservedDoc], list[str]]:
    docs: dict[str, _ObservedDoc] = {}
    warnings: list[str] = []
    if not directory.is_dir():
        return docs, warnings

    for entry in sorted(directory.iterdir()):
        if entry.name in _SKIP_FILES or not entry.name.endswith(".md"):
            continue
        if entry.is_symlink() or not entry.is_file():
            continue
        if not _LESSON_FILE_RE.match(entry.name):
            continue
        try:
            raw = entry.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            warnings.append(f"unreadable:{entry.name}:{exc}")
            continue
        meta, _ = parse_frontmatter(text)
        expected_id = entry.stem
        doc_id = meta.get("id", expected_id)
        if doc_id != expected_id:
            warnings.append(f"id-mismatch:{entry.name}:{doc_id}")
            continue
        docs[doc_id] = _ObservedDoc(
            doc_id=doc_id,
            path=entry,
            raw_bytes=raw,
            sha256=_sha256_bytes(raw),
            text=text,
        )
    return docs, warnings


def _render_lessons_index(directory: Path) -> str:
    """Rebuild a clean deterministic Markdown INDEX.md from lesson files."""
    active_rows: list[str] = []
    retired_rows: list[str] = []
    for entry in sorted(directory.glob("L-*.md")):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            text = entry.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        meta, body = parse_frontmatter(text)
        title = meta.get("title", "")
        if not title:
            for line in body.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
        title = title or entry.stem
        raw_tags = meta.get("tags", "").strip("[] ")
        tag_suffix = f" `[{raw_tags}]`" if raw_tags else ""
        vis_suffix = " [local-only]" if meta.get("visibility", "").lower() != "shared" else ""
        row = f"- [{entry.stem}]({entry.name}) — {title}{tag_suffix}{vis_suffix}"
        if meta.get("status", "").lower() in {"retired", "deprecated"}:
            retired_rows.append(row)
        else:
            active_rows.append(row)

    lines = ["# Lessons Index", "", "## Active", ""]
    lines.extend(active_rows)
    if retired_rows:
        lines.extend(["", "## Retired", ""])
        lines.extend(retired_rows)
    lines.append("")
    return "\n".join(lines)


class PeerSyncEngine:
    """Deterministic local Markdown <-> git publisher sync engine with privacy gate."""

    def __init__(self, config: KyMemConfig) -> None:
        self.config = config
        self.sync = config.sync

    def _require_publisher(self) -> Path:
        if self.sync.publisher_repo is None:
            raise SyncError(
                "sync.publisher_repo is not configured; set [sync].publisher_repo or KYMEM_SYNC_REPO."
            )
        if not self.sync.publisher_repo.is_dir():
            raise SyncError(f"Publisher repository does not exist: {self.sync.publisher_repo}")
        return self.sync.publisher_repo

    def _baseline_path(self) -> Path:
        return self.sync.audit_dir / "peer-baseline.json"

    def _last_sync_path(self) -> Path:
        return self.sync.audit_dir / "peer-last-sync.json"

    def _history_path(self) -> Path:
        return self.sync.audit_dir / "peer-history.jsonl"

    def _load_baseline(self) -> dict[str, Any]:
        path = self._baseline_path()
        if not path.is_file():
            return {"lessons": {}, "exports": {}, "last_remote_ok_utc": None}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"lessons": {}, "exports": {}, "last_remote_ok_utc": None}
        if not isinstance(raw, dict):
            return {"lessons": {}, "exports": {}, "last_remote_ok_utc": None}
        raw.setdefault("lessons", {})
        raw.setdefault("exports", {})
        raw.setdefault("last_remote_ok_utc", None)
        return raw

    def _save_baseline(self, data: dict[str, Any]) -> None:
        payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _atomic_write_bytes(self._baseline_path(), payload, mode=0o600)

    def _prepare_git(self, publisher: Path, *, fetch: bool) -> str:
        if not _is_git_repo(publisher):
            raise SyncError(f"Publisher path is not a git repository: {publisher}")

        email = _run_git(publisher, ["config", "user.email"], check=False).stdout.strip()
        if self.sync.noreply_suffix and not email.endswith(self.sync.noreply_suffix):
            raise SyncError(
                f"Publisher git user.email ({email!r}) must end with {self.sync.noreply_suffix!r}."
            )

        branch = _run_git(publisher, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
        if branch != self.sync.branch:
            raise SyncError(f"Publisher repo is on branch {branch!r}, expected {self.sync.branch!r}.")

        status = _run_git(publisher, ["status", "--porcelain"]).stdout.strip()
        if status:
            raise SyncError(f"Publisher repo has uncommitted changes:\n{status}")

        remote_url = ""
        rem_proc = _run_git(publisher, ["remote", "get-url", "origin"], check=False)
        if rem_proc.returncode == 0:
            remote_url = rem_proc.stdout.strip()

        if self.sync.expected_remotes:
            if remote_url not in self.sync.expected_remotes:
                raise SyncError(
                    f"Publisher origin {remote_url!r} is not in sync.expected_remotes."
                )

        if fetch and remote_url:
            _run_git(publisher, ["fetch", "origin", self.sync.branch])
            counts = _run_git(
                publisher,
                ["rev-list", "--left-right", "--count", f"HEAD...origin/{self.sync.branch}"],
            ).stdout.strip()
            parts = counts.split()
            ahead = int(parts[0]) if len(parts) == 2 else 0
            behind = int(parts[1]) if len(parts) == 2 else 0
            if behind > 0:
                if ahead == 0:
                    _run_git(publisher, ["merge", "--ff-only", f"origin/{self.sync.branch}"])
                else:
                    rb = _run_git(publisher, ["rebase", f"origin/{self.sync.branch}"], check=False)
                    if rb.returncode != 0:
                        _run_git(publisher, ["rebase", "--abort"], check=False)
                        raise SyncError(f"Rebase against origin/{self.sync.branch} failed: {rb.stderr}")

        return remote_url

    def _verify_private_github_repo(self) -> None:
        if not self.sync.require_private_remote:
            return
        if not self.sync.github_repo:
            raise SyncError(
                "Refusing push: sync.require_private_remote is true but sync.github_repo is empty."
            )
        try:
            proc = subprocess.run(
                ["gh", "api", f"repos/{self.sync.github_repo}", "--jq", ".private"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SyncError(f"Unable to verify GitHub repo privacy: {exc}") from exc
        if proc.returncode != 0 or proc.stdout.strip().lower() != "true":
            raise SyncError(
                f"Refusing push: GitHub repo {self.sync.github_repo!r} is not confirmed private "
                f"(stdout={proc.stdout.strip()!r}, stderr={proc.stderr.strip()!r})."
            )

    def _write_conflict_dump(
        self,
        doc_id: str,
        repo_doc: _ObservedDoc | None,
        git_doc: _ObservedDoc | None,
    ) -> str:
        sig = _sha256_bytes(
            (repo_doc.raw_bytes if repo_doc else b"") + (git_doc.raw_bytes if git_doc else b"")
        )[:12]
        conflict_dir = self.sync.audit_dir / "conflicts" / f"lessons-{doc_id}-{sig}"
        conflict_dir.mkdir(parents=True, exist_ok=True)
        if repo_doc is not None:
            _atomic_write_bytes(conflict_dir / "repo.md", repo_doc.raw_bytes, mode=0o600)
        if git_doc is not None:
            _atomic_write_bytes(conflict_dir / "git.md", git_doc.raw_bytes, mode=0o600)
        return str(conflict_dir)

    def _cas_write_repo(self, target: Path, expected_before: bytes | None, new_bytes: bytes, doc_id: str) -> None:
        repo_root = self.config.workspace_dir
        in_repo = _is_git_repo(repo_root) and target.resolve(strict=False).is_relative_to(
            repo_root.resolve(strict=False)
        )
        if in_repo:
            rel = str(target.resolve(strict=False).relative_to(repo_root.resolve(strict=False)))
            dirty = _run_git(repo_root, ["status", "--porcelain", "--", rel]).stdout.strip()
            if dirty:
                raise SyncError(f"Local workspace file has uncommitted edits: {rel}")

        current = target.read_bytes() if target.is_file() else None
        if current != expected_before:
            raise SyncError(f"CAS mismatch before writing local lesson {doc_id}")

        _atomic_write_bytes(target, new_bytes)

        if in_repo:
            rel = str(target.resolve(strict=False).relative_to(repo_root.resolve(strict=False)))
            _run_git(repo_root, ["add", "--", rel])
            _run_git(
                repo_root,
                ["commit", "--only", "-m", f"lesson: {doc_id} (synced from git)", "--", rel],
            )

    def _export_references(
        self,
        publisher: Path,
        baseline: dict[str, Any],
        *,
        dry_run: bool,
        report: dict[str, Any],
    ) -> list[str]:
        export_pairs: list[tuple[Path, Path]] = []
        guides_root = self.config.rules.source_dir / self.config.rules.guides_dir
        for guide in self.config.rules.guides:
            src = guides_root / guide
            if src.is_file():
                export_pairs.append((src, publisher / "rules" / self.config.rules.guides_dir / guide))
        template_src = self.sync.lessons_dir / "TEMPLATE.md"
        if template_src.is_file():
            export_pairs.append((template_src, publisher / "lessons" / "TEMPLATE.md"))
        if self.sync.usage_file.is_file():
            export_pairs.append((self.sync.usage_file, publisher / "rules" / self.sync.usage_file.name))

        planned: list[tuple[Path, bytes, str]] = []
        export_base: dict[str, str] = baseline.get("exports", {})

        for src, dst in export_pairs:
            raw_text = src.read_text(encoding="utf-8")
            redacted = redact_machine_paths(raw_text)
            issues = publication_issues(redacted, document=False)
            rel_key = dst.relative_to(publisher).as_posix()
            if issues:
                report["blocked"].append({"key": f"export:{rel_key}", "issues": issues})
                return []
            desired_bytes = redacted.encode("utf-8")
            desired_hash = _sha256_bytes(desired_bytes)
            if dst.is_file():
                current_bytes = dst.read_bytes()
                current_hash = _sha256_bytes(current_bytes)
                if current_hash == desired_hash:
                    continue
                prev_hash = export_base.get(rel_key)
                if prev_hash is not None and current_hash != prev_hash:
                    report["conflicts"].append({"key": f"export:{rel_key}", "reason": "publisher-edited"})
                    return []
            planned.append((dst, desired_bytes, rel_key))

        changed_rels: list[str] = []
        if not dry_run:
            for dst, desired_bytes, rel_key in planned:
                _atomic_write_bytes(dst, desired_bytes)
                export_base[rel_key] = _sha256_bytes(desired_bytes)
                changed_rels.append(rel_key)
                report["actions"].append({"op": "export", "target": rel_key})
            baseline["exports"] = export_base
        else:
            for _dst, _bytes, rel_key in planned:
                report["actions"].append({"op": "export", "target": rel_key, "dry_run": True})
        return changed_rels

    def run(
        self,
        *,
        dry_run: bool = False,
        fetch: bool = True,
        push: bool = True,
        force: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Execute one full peer reconciliation cycle."""
        publisher = self._require_publisher()
        self.sync.audit_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.sync.audit_dir / "peer-sync.lock"
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0, {"skipped": "another synchronization is running"}

            remote_url = self._prepare_git(publisher, fetch=(fetch and not dry_run))
            baseline = self._load_baseline()
            lesson_base: dict[str, str] = baseline.get("lessons", {})

            repo_docs, repo_warn = _observe_lessons_dir(self.sync.lessons_dir)
            git_lessons_dir = publisher / "lessons"
            git_docs, git_warn = _observe_lessons_dir(git_lessons_dir)

            report: dict[str, Any] = {
                "utc": _utc_now(),
                "dry_run": dry_run,
                "remote": remote_url,
                "actions": [],
                "conflicts": [],
                "blocked": [],
                "held": [],
                "retraction_needed": [],
                "warnings": [*repo_warn, *git_warn],
                "local_only": [],
            }

            all_ids = sorted(set(repo_docs) | set(git_docs))
            pending_git_paths: list[str] = []
            synced_doc_ids: list[str] = []
            repo_modified = False

            for doc_id in all_ids:
                key = f"lessons:{doc_id}"
                r_doc = repo_docs.get(doc_id)
                g_doc = git_docs.get(doc_id)

                # Privacy gate: evaluate whether local copy may live on git peer.
                git_eligible = True
                if r_doc is not None:
                    issues = publication_issues(r_doc.text, document=True)
                    if issues:
                        git_eligible = False
                        if issues == ["visibility-not-shared"]:
                            report["local_only"].append(doc_id)
                        else:
                            report["blocked"].append({"key": key, "issues": issues})
                        if g_doc is not None:
                            report["retraction_needed"].append(doc_id)
                        continue

                if not git_eligible:
                    continue

                force_side = force.get(key) if force else None
                decision = decide_peer_action(
                    {"repo": r_doc.sha256 if r_doc else None, "git": g_doc.sha256 if g_doc else None},
                    lesson_base.get(doc_id),
                    ("repo", "git"),
                    force_keep=force_side,
                )

                if decision.action == "noop":
                    continue
                if decision.action == "deletion-held":
                    report["held"].append({"key": key, "reason": decision.reason})
                    continue
                if decision.action == "conflict":
                    entry: dict[str, Any] = {"key": key, "reason": decision.reason}
                    if not dry_run:
                        entry["dump"] = self._write_conflict_dump(doc_id, r_doc, g_doc)
                    report["conflicts"].append(entry)
                    continue

                if decision.action == "copy":
                    src_doc = r_doc if decision.source == "repo" else g_doc
                    assert src_doc is not None
                    for target_side in decision.targets:
                        if target_side == "git":
                            issues = publication_issues(src_doc.text, document=True)
                            if issues:
                                report["blocked"].append({"key": key, "issues": issues})
                                continue
                            dst_path = git_lessons_dir / f"{doc_id}.md"
                            rel = dst_path.relative_to(publisher).as_posix()
                            report["actions"].append(
                                {"op": "copy", "key": key, "from": decision.source, "to": "git"}
                            )
                            if not dry_run:
                                cur = dst_path.read_bytes() if dst_path.is_file() else None
                                expected = g_doc.raw_bytes if g_doc else None
                                if cur != expected:
                                    report["held"].append({"key": key, "reason": "git-cas-mismatch"})
                                    continue
                                _atomic_write_bytes(dst_path, src_doc.raw_bytes)
                                pending_git_paths.append(rel)
                                synced_doc_ids.append(doc_id)
                        elif target_side == "repo":
                            dst_path = self.sync.lessons_dir / f"{doc_id}.md"
                            report["actions"].append(
                                {"op": "copy", "key": key, "from": decision.source, "to": "repo"}
                            )
                            if not dry_run:
                                try:
                                    self._cas_write_repo(
                                        dst_path,
                                        r_doc.raw_bytes if r_doc else None,
                                        src_doc.raw_bytes,
                                        doc_id,
                                    )
                                    repo_modified = True
                                except SyncError as exc:
                                    report["held"].append({"key": key, "reason": str(exc)})

            export_rels = self._export_references(publisher, baseline, dry_run=dry_run, report=report)
            pending_git_paths.extend(export_rels)

            if not dry_run:
                # Refresh INDEX.md on both peers when lessons changed.
                if repo_modified and self.sync.lessons_dir.is_dir():
                    idx_path = self.sync.lessons_dir / "INDEX.md"
                    rendered = _render_lessons_index(self.sync.lessons_dir).encode("utf-8")
                    if not idx_path.is_file() or idx_path.read_bytes() != rendered:
                        _atomic_write_bytes(idx_path, rendered)
                        ws_resolved = self.config.workspace_dir.resolve(strict=False)
                        idx_resolved = idx_path.resolve(strict=False)
                        if _is_git_repo(self.config.workspace_dir) and idx_resolved.is_relative_to(ws_resolved):
                            rel_idx = str(idx_resolved.relative_to(ws_resolved))
                            _run_git(self.config.workspace_dir, ["add", "--", rel_idx])
                            _run_git(
                                self.config.workspace_dir,
                                ["commit", "--only", "-m", "lesson: refresh INDEX.md", "--", rel_idx],
                            )

                if synced_doc_ids and git_lessons_dir.is_dir():
                    git_idx = git_lessons_dir / "INDEX.md"
                    rendered_git = _render_lessons_index(git_lessons_dir).encode("utf-8")
                    if not git_idx.is_file() or git_idx.read_bytes() != rendered_git:
                        _atomic_write_bytes(git_idx, rendered_git)
                        pending_git_paths.append(git_idx.relative_to(publisher).as_posix())

                unique_git_paths = sorted(set(pending_git_paths))
                if unique_git_paths:
                    _run_git(publisher, ["add", "--", *unique_git_paths])
                    diff_cached = _run_git(publisher, ["diff", "--cached", "--name-only"]).stdout.strip()
                    if diff_cached:
                        lines = [f"sync: update {len(unique_git_paths)} shared file(s)", ""]
                        for doc_id in synced_doc_ids:
                            lines.append(f"- {doc_id}")
                        if export_rels:
                            lines.append("- reference exports")
                        _run_git(publisher, ["commit", "-m", "\n".join(lines)])
                        report["commit"] = _run_git(publisher, ["rev-parse", "HEAD"]).stdout.strip()

                if push and remote_url:
                    ahead_proc = _run_git(
                        publisher,
                        ["rev-list", "--count", f"origin/{self.sync.branch}..HEAD"],
                        check=False,
                    )
                    ahead = int(ahead_proc.stdout.strip() or "0") if ahead_proc.returncode == 0 else 0
                    if ahead > 0:
                        self._verify_private_github_repo()
                        _run_git(publisher, ["push", "origin", self.sync.branch])
                        report["push"] = "pushed"
                    baseline["last_remote_ok_utc"] = _utc_now()

                # Converge baseline for all aligned shared docs.
                new_repo_docs, _ = _observe_lessons_dir(self.sync.lessons_dir)
                new_git_docs, _ = _observe_lessons_dir(git_lessons_dir)
                for doc_id in sorted(set(new_repo_docs) & set(new_git_docs)):
                    if new_repo_docs[doc_id].sha256 == new_git_docs[doc_id].sha256:
                        lesson_base[doc_id] = new_repo_docs[doc_id].sha256
                baseline["lessons"] = lesson_base
                self._save_baseline(baseline)

                last_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
                _atomic_write_bytes(self._last_sync_path(), last_bytes, mode=0o600)
                with self._history_path().open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(report, sort_keys=True) + "\n")

            exit_code = 3 if (report["conflicts"] or report["blocked"]) else 0
            return exit_code, report
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(lock_fd)

    def resolve(self, key: str, *, keep: str, push: bool = True) -> tuple[int, dict[str, Any]]:
        """Force-resolve a conflicted lesson by keeping ``repo`` or ``git``."""
        if keep not in {"repo", "git"}:
            raise SyncError(f"Unsupported --keep side: {keep!r} (expected 'repo' or 'git')")
        return self.run(dry_run=False, fetch=True, push=push, force={key: keep})

    def baseline(self, *, source: str) -> dict[str, Any]:
        """Record current lesson hashes from ``repo`` or ``git`` as the sync baseline."""
        if source not in {"repo", "git"}:
            raise SyncError(f"Unsupported --from side: {source!r} (expected 'repo' or 'git')")
        if source == "repo":
            docs, _ = _observe_lessons_dir(self.sync.lessons_dir)
        else:
            publisher = self._require_publisher()
            docs, _ = _observe_lessons_dir(publisher / "lessons")

        self.sync.audit_dir.mkdir(parents=True, exist_ok=True)
        base = self._load_baseline()
        base["lessons"] = {doc_id: doc.sha256 for doc_id, doc in docs.items()}
        self._save_baseline(base)
        return {"recorded": len(docs), "source": source}
