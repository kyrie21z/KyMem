"""Standardized offline and live-hybrid evaluation harness for KyMem recall."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
from typing import Any, Literal

from kymem.config import KyMemConfig, load_config
from kymem.recall.bge_client import build_daemon_env, find_node_bin, health_bge_daemon, query_bge_daemon
from kymem.recall.hook import RecallEngine
from kymem.recall.lexical import (
    STOPWORDS,
    TOKEN_RE,
    is_trivial_input,
    parse_index_entries,
    term_in_text,
)

EvalMode = Literal["auto", "offline", "hybrid"]
_LEGACY_ASCII_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class EvalDoc:
    """Single synthetic document in an evaluation dataset."""

    entry_id: str
    kind: str
    section: str
    title: str
    tags: tuple[str, ...]
    body: str
    retired: bool = False


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """Single evaluation query with expected document IDs (empty for negatives)."""

    query_id: str
    category: str
    query: str
    expected_ids: tuple[str, ...]

    @property
    def is_negative(self) -> bool:
        return len(self.expected_ids) == 0


@dataclass(frozen=True, slots=True)
class EvalDataset:
    """Parsed benchmark dataset."""

    name: str
    description: str
    path: Path
    corpus: tuple[EvalDoc, ...]
    queries: tuple[EvalQuery, ...]


@dataclass(frozen=True, slots=True)
class EvalModeMetrics:
    """Aggregated retrieval metrics for one recall backend/mode."""

    mode: str
    positive_queries: int
    negative_queries: int
    r_at_1: float
    r_at_3: float
    mrr: float
    fp: int
    retired_hits: int
    p50_ms: float
    p95_ms: float
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    failures: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failures"] = list(self.failures)
        return data


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Full benchmark report returned by ``run_eval``."""

    dataset_name: str
    dataset_path: str
    corpus_active: int
    corpus_retired: int
    queries_total: int
    positive_queries: int
    negative_queries: int
    requested_mode: str
    bge_available: bool
    bge_note: str
    modes: dict[str, EvalModeMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_path": self.dataset_path,
            "corpus_active": self.corpus_active,
            "corpus_retired": self.corpus_retired,
            "queries_total": self.queries_total,
            "positive_queries": self.positive_queries,
            "negative_queries": self.negative_queries,
            "requested_mode": self.requested_mode,
            "bge_available": self.bge_available,
            "bge_note": self.bge_note,
            "modes": {k: v.to_dict() for k, v in self.modes.items()},
        }


def default_dataset_path() -> Path:
    """Locate the bundled synthetic benchmark dataset."""
    candidates = (
        Path(__file__).resolve().parents[3] / "eval" / "benchmark_dataset.json",
        Path.cwd() / "eval" / "benchmark_dataset.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_eval_dataset(path: Path | str | None = None) -> EvalDataset:
    """Load and validate a JSON evaluation dataset."""
    resolved = Path(path).expanduser().resolve() if path is not None else default_dataset_path()
    if not resolved.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {resolved}")

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Evaluation dataset root must be a JSON object")

    corpus_raw = raw.get("corpus")
    queries_raw = raw.get("queries")
    if not isinstance(corpus_raw, list) or not isinstance(queries_raw, list):
        raise ValueError("Evaluation dataset must define 'corpus' and 'queries' lists")

    corpus: list[EvalDoc] = []
    for item in corpus_raw:
        corpus.append(
            EvalDoc(
                entry_id=str(item["id"]),
                kind=str(item.get("kind", "lesson")),
                section=str(item.get("section", "General")),
                title=str(item["title"]),
                tags=tuple(str(t) for t in item.get("tags", ())),
                body=str(item.get("body", "")),
                retired=bool(item.get("retired", False)),
            )
        )

    queries: list[EvalQuery] = []
    for item in queries_raw:
        queries.append(
            EvalQuery(
                query_id=str(item["id"]),
                category=str(item.get("category", "general")),
                query=str(item["query"]),
                expected_ids=tuple(str(e) for e in item.get("expected_ids", ())),
            )
        )

    return EvalDataset(
        name=str(raw.get("name", resolved.stem)),
        description=str(raw.get("description", "")),
        path=resolved,
        corpus=tuple(corpus),
        queries=tuple(queries),
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 3)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def _materialize_workspace(dataset: EvalDataset, root: Path) -> Path:
    """Write synthetic Markdown corpus and INDEX.md files into an isolated temp workspace."""
    ws = root / "workspace"
    lessons_dir = ws / "lessons"
    refs_dir = ws / "references"
    lessons_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    lessons_by_section: dict[str, list[EvalDoc]] = defaultdict(list)
    retired_lessons: list[EvalDoc] = []
    refs_by_section: dict[str, list[EvalDoc]] = defaultdict(list)

    for doc in dataset.corpus:
        target_dir = lessons_dir if doc.kind == "lesson" else refs_dir
        content = f"---\nid: {doc.entry_id}\n---\n\n# {doc.title}\n\n{doc.body}\n"
        (target_dir / f"{doc.entry_id}.md").write_text(content, encoding="utf-8")
        if doc.kind == "lesson":
            if doc.retired:
                retired_lessons.append(doc)
            else:
                lessons_by_section[doc.section].append(doc)
        else:
            refs_by_section[doc.section].append(doc)

    lesson_lines = ["# Lessons", ""]
    for section, docs in lessons_by_section.items():
        lesson_lines.append(f"## {section}")
        for doc in docs:
            tag_str = f" `[{', '.join(doc.tags)}]`" if doc.tags else ""
            lesson_lines.append(f"- [{doc.entry_id}]({doc.entry_id}.md) — {doc.title}{tag_str}")
        lesson_lines.append("")
    if retired_lessons:
        lesson_lines.append("## Retired")
        for doc in retired_lessons:
            tag_str = f" `[{', '.join(doc.tags)}]`" if doc.tags else ""
            lesson_lines.append(f"- [{doc.entry_id}]({doc.entry_id}.md) — {doc.title}{tag_str}")
        lesson_lines.append("")
    (lessons_dir / "INDEX.md").write_text("\n".join(lesson_lines), encoding="utf-8")

    ref_lines = ["# References", ""]
    for section, docs in refs_by_section.items():
        ref_lines.append(f"## {section}")
        for doc in docs:
            tag_str = f" `[{', '.join(doc.tags)}]`" if doc.tags else ""
            ref_lines.append(f"- [{doc.entry_id}]({doc.entry_id}.md) — {doc.title}{tag_str}")
        ref_lines.append("")
    (refs_dir / "INDEX.md").write_text("\n".join(ref_lines), encoding="utf-8")

    return ws


def _legacy_v1_search(query: str, ws: Path, *, top_k: int = 3) -> list[str]:
    """Phase 1 whole-run token-overlap INDEX matcher used as an apples-to-apples baseline."""
    if is_trivial_input(query):
        return []
    seen: set[str] = set()
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(query):
        tok = match.group(0).lower()
        if tok in STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
    if not tokens:
        return []

    entries = [
        *parse_index_entries(ws / "lessons" / "INDEX.md", kind="lesson", stop_at_retired=True),
        *parse_index_entries(ws / "references" / "INDEX.md", kind="ref", stop_at_retired=False),
    ]
    scored: list[tuple[float, str, str]] = []
    for entry in entries:
        haystack = f"{entry.entry_id} {entry.title} {' '.join(entry.tags)} {entry.section}".lower()
        ascii_words = set(_LEGACY_ASCII_RE.findall(haystack))
        tag_words: set[str] = set()
        for t in entry.tags:
            tag_words.add(t)
            tag_words.update(_LEGACY_ASCII_RE.findall(t))
        matched = 0
        tag_boost = 0
        for tok in tokens:
            if term_in_text(tok, haystack, ascii_words):
                matched += 1
            if term_in_text(tok, " ".join(entry.tags), tag_words):
                tag_boost += 1
        if matched < 2 and tag_boost < 1:
            continue
        score = float(matched) + 0.5 * float(tag_boost)
        scored.append((score, entry.key, entry.entry_id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [entry_id for _, _, entry_id in scored[:top_k]]


def _has_local_bge_runtime(config: KyMemConfig) -> tuple[bool, str]:
    """Check whether Node, daemon script, runtime node_modules, and cached HF model exist locally."""
    node_bin = find_node_bin(config.recall.node_bin)
    if node_bin is None:
        return False, "node binary not found"
    daemon_script = config.resolved_daemon_bin()
    if not daemon_script.is_file():
        return False, "daemon.mjs not found"
    if not (config.recall.runtime_dir / "node_modules").is_dir():
        return False, f"BGE runtime dependencies not installed in {config.recall.runtime_dir}"
    hf_dir = config.recall.hf_cache_dir
    if not hf_dir.is_dir() or not any(hf_dir.rglob("*.onnx")):
        return False, f"No cached ONNX model found under {hf_dir}"
    return True, "local BGE runtime & cached ONNX model available"


def _evaluate_runner(
    mode_name: str,
    dataset: EvalDataset,
    runner: Any,
    *,
    retired_ids: frozenset[str],
) -> EvalModeMetrics:
    pos_count = 0
    neg_count = 0
    r1_hits = 0
    r3_hits = 0
    mrr_sum = 0.0
    fp_count = 0
    retired_hits = 0
    latencies_ms: list[float] = []
    cat_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"total": 0.0, "r1": 0.0, "r3": 0.0, "mrr": 0.0, "fp": 0.0}
    )
    failures: list[dict[str, Any]] = []

    for q in dataset.queries:
        started = time.perf_counter()
        hit_ids: list[str] = runner(q)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(elapsed_ms)

        if any(hid in retired_ids for hid in hit_ids):
            retired_hits += 1

        bucket = cat_stats[q.category]
        bucket["total"] += 1.0

        if q.is_negative:
            neg_count += 1
            if hit_ids:
                fp_count += 1
                bucket["fp"] += 1.0
                failures.append(
                    {
                        "query_id": q.query_id,
                        "category": q.category,
                        "kind": "false_positive",
                        "returned": hit_ids[:3],
                    }
                )
            continue

        pos_count += 1
        expected = set(q.expected_ids)
        top3 = hit_ids[:3]
        first_rank = 0
        for rank, hid in enumerate(top3, start=1):
            if hid in expected:
                first_rank = rank
                break

        if first_rank == 1:
            r1_hits += 1
            r3_hits += 1
            mrr_sum += 1.0
            bucket["r1"] += 1.0
            bucket["r3"] += 1.0
            bucket["mrr"] += 1.0
        elif first_rank > 1:
            r3_hits += 1
            rr = 1.0 / float(first_rank)
            mrr_sum += rr
            bucket["r3"] += 1.0
            bucket["mrr"] += rr
        else:
            failures.append(
                {
                    "query_id": q.query_id,
                    "category": q.category,
                    "kind": "miss",
                    "expected": list(q.expected_ids),
                    "returned": top3,
                }
            )

    by_category: dict[str, dict[str, Any]] = {}
    for cat, vals in sorted(cat_stats.items()):
        total = int(vals["total"])
        if cat.startswith("negative"):
            by_category[cat] = {"queries": total, "fp": int(vals["fp"])}
        else:
            by_category[cat] = {
                "queries": total,
                "r_at_1": round(vals["r1"] / total, 4) if total else 0.0,
                "r_at_3": round(vals["r3"] / total, 4) if total else 0.0,
                "mrr": round(vals["mrr"] / total, 4) if total else 0.0,
            }

    return EvalModeMetrics(
        mode=mode_name,
        positive_queries=pos_count,
        negative_queries=neg_count,
        r_at_1=round(r1_hits / pos_count, 4) if pos_count else 0.0,
        r_at_3=round(r3_hits / pos_count, 4) if pos_count else 0.0,
        mrr=round(mrr_sum / pos_count, 4) if pos_count else 0.0,
        fp=fp_count,
        retired_hits=retired_hits,
        p50_ms=_percentile(latencies_ms, 50.0),
        p95_ms=_percentile(latencies_ms, 95.0),
        by_category=by_category,
        failures=tuple(failures),
    )


def _make_eval_config(
    base_config: KyMemConfig | None,
    tmp_root: Path,
    ws: Path,
    *,
    bge_enabled: bool,
) -> KyMemConfig:
    data_dir = tmp_root / "data"
    sock_path = tmp_root / "eval_bge.sock"
    index_path = tmp_root / "eval_vectors.json"
    lines = [
        "[paths]",
        f'home = "{data_dir.as_posix()}"',
        f'workspace = "{ws.as_posix()}"',
        "",
        "[recall]",
        f"enabled = {'true' if bge_enabled else 'false'}",
        f'socket = "{sock_path.as_posix()}"',
        f'index = "{index_path.as_posix()}"',
        "top_k = 3",
        "idle_ttl_ms = 60000",
    ]
    if base_config is not None:
        lines.extend(
            [
                f'cache_root = "{base_config.recall.cache_root.as_posix()}"',
                f'hf_cache_dir = "{base_config.recall.hf_cache_dir.as_posix()}"',
                f'runtime_dir = "{base_config.recall.runtime_dir.as_posix()}"',
                f'model_id = "{base_config.recall.model_id}"',
                f"model_dim = {base_config.recall.model_dim}",
                f"rrf_k = {base_config.recall.rrf_k}",
                f"rrf_weight_vector = {base_config.recall.rrf_weight_vector}",
                f"rrf_weight_lexical = {base_config.recall.rrf_weight_lexical}",
                f"rrf_weight_signature = {base_config.recall.rrf_weight_signature}",
                f"rrf_min_score = {base_config.recall.rrf_min_score}",
                f"vector_solo_min_score = {base_config.recall.vector_solo_min_score}",
                f"mmr_lambda = {base_config.recall.mmr_lambda}",
                f"mmr_dup_threshold = {base_config.recall.mmr_dup_threshold}",
                f"max_snippet_chars = {base_config.recall.max_snippet_chars}",
            ]
        )
        if base_config.recall.node_bin is not None:
            lines.append(f'node_bin = "{base_config.recall.node_bin.as_posix()}"')

    cfg_path = tmp_root / "eval_config.toml"
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_config(cfg_path, env={}, home_dir=tmp_root / "fake_home")


def _run_with_ephemeral_bge(
    eval_cfg: KyMemConfig,
    dataset: EvalDataset,
    retired_ids: frozenset[str],
    *,
    startup_timeout_s: float = 20.0,
) -> tuple[EvalModeMetrics | None, EvalModeMetrics | None, str]:
    """Start an isolated ephemeral BGE daemon on the synthetic corpus and evaluate vector + hybrid."""
    node_bin = find_node_bin(eval_cfg.recall.node_bin)
    daemon_script = eval_cfg.resolved_daemon_bin()
    if node_bin is None or not daemon_script.is_file():
        return None, None, "node or daemon.mjs unavailable"

    env = build_daemon_env(eval_cfg)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["KYMEM_RECALL_LOCK"] = str(eval_cfg.recall_socket.with_suffix(".lock"))
    env["BGE_RECALL_LOCK"] = env["KYMEM_RECALL_LOCK"]
    env["BGE_RECALL_LOG_PATH"] = str(eval_cfg.recall_socket.parent / "daemon.log")
    env["KYMEM_RECALL_DAEMON_LOG_PATH"] = env["BGE_RECALL_LOG_PATH"]

    proc = subprocess.Popen(
        [str(node_bin), str(daemon_script)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            health = health_bge_daemon(eval_cfg, timeout_s=0.2)
            if health is not None and health.get("ok"):
                ready = True
                break
            time.sleep(0.1)

        if not ready:
            stderr_tail = ""
            if proc.poll() is not None and proc.stderr is not None:
                stderr_tail = proc.stderr.read().decode("utf-8", errors="replace")[-240:].strip()
            return None, None, f"ephemeral BGE daemon failed to start ({stderr_tail or 'timeout'})"

        # Warm the daemon & corpus cache before timing.
        engine = RecallEngine(eval_cfg)
        _ = engine.search(
            "proxy", top_k=3, lexical_only=False, allow_spawn=False, record_telemetry=False
        )

        def _vector_runner(q: EvalQuery) -> list[str]:
            if is_trivial_input(q.query):
                return []
            resp = query_bge_daemon(eval_cfg, q.query, top_k=3, allow_spawn=False)
            if not resp:
                return []
            return [str(h.get("id") or "") for h in resp.get("hits", []) if isinstance(h, dict)]

        def _hybrid_runner(q: EvalQuery) -> list[str]:
            resp = engine.search(
                q.query,
                top_k=3,
                lexical_only=False,
                allow_spawn=False,
                apply_skip_filter=True,
                record_telemetry=False,
            )
            return [h.entry_id for h in resp.hits]

        vec_metrics = _evaluate_runner("vector_bge", dataset, _vector_runner, retired_ids=retired_ids)
        hyb_metrics = _evaluate_runner("hybrid", dataset, _hybrid_runner, retired_ids=retired_ids)
        return vec_metrics, hyb_metrics, "live ephemeral BGE daemon evaluated"
    finally:
        try:
            if hasattr(os, "killpg"):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:  # noqa: BLE001
            try:
                if hasattr(os, "killpg"):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass


def run_eval(
    config: KyMemConfig | None = None,
    *,
    dataset_path: Path | str | None = None,
    mode: EvalMode = "auto",
) -> EvalReport:
    """Execute the standardized recall evaluation benchmark and return structured metrics."""
    dataset = load_eval_dataset(dataset_path)
    retired_ids = frozenset(doc.entry_id for doc in dataset.corpus if doc.retired)
    active_count = sum(1 for doc in dataset.corpus if not doc.retired)
    retired_count = len(retired_ids)
    pos_queries = sum(1 for q in dataset.queries if not q.is_negative)
    neg_queries = sum(1 for q in dataset.queries if q.is_negative)

    modes: dict[str, EvalModeMetrics] = {}
    bge_available = False
    bge_note = "offline mode requested"

    with tempfile.TemporaryDirectory(prefix="kymem-eval-") as raw_tmp:
        tmp_root = Path(raw_tmp)
        ws = _materialize_workspace(dataset, tmp_root)

        # 1. Phase 1 baseline (naive whole-run lexical matcher).
        modes["legacy_v1"] = _evaluate_runner(
            "legacy_v1",
            dataset,
            lambda q: _legacy_v1_search(q.query, ws, top_k=3),
            retired_ids=retired_ids,
        )

        # 2. Phase 2 offline (BM25 CJK 2-gram + verbatim signatures + RRF + MMR).
        offline_cfg = _make_eval_config(config, tmp_root, ws, bge_enabled=False)
        offline_engine = RecallEngine(offline_cfg)
        # Warm mtime corpus cache so latency reflects hot-path query execution.
        _ = offline_engine.search(
            "proxy", top_k=3, lexical_only=True, allow_spawn=False, record_telemetry=False
        )

        modes["offline_hybrid"] = _evaluate_runner(
            "offline_hybrid",
            dataset,
            lambda q: [
                h.entry_id
                for h in offline_engine.search(
                    q.query,
                    top_k=3,
                    lexical_only=True,
                    allow_spawn=False,
                    apply_skip_filter=True,
                    record_telemetry=False,
                ).hits
            ],
            retired_ids=retired_ids,
        )

        # 3. Live BGE hybrid mode (auto when local runtime + cached model exist, or explicit hybrid).
        if mode != "offline" and config is not None:
            has_bge, reason = _has_local_bge_runtime(config)
            if has_bge:
                live_cfg = _make_eval_config(config, tmp_root, ws, bge_enabled=True)
                vec_m, hyb_m, note = _run_with_ephemeral_bge(live_cfg, dataset, retired_ids)
                bge_note = note
                if vec_m is not None and hyb_m is not None:
                    bge_available = True
                    modes["vector_bge"] = vec_m
                    modes["hybrid"] = hyb_m
            else:
                bge_note = reason
        elif mode == "hybrid" and config is None:
            bge_note = "no KyMemConfig supplied for BGE runtime lookup"

    return EvalReport(
        dataset_name=dataset.name,
        dataset_path=str(dataset.path),
        corpus_active=active_count,
        corpus_retired=retired_count,
        queries_total=len(dataset.queries),
        positive_queries=pos_queries,
        negative_queries=neg_queries,
        requested_mode=mode,
        bge_available=bge_available,
        bge_note=bge_note,
        modes=modes,
    )


def format_eval_report(report: EvalReport) -> str:
    """Format an ``EvalReport`` as a concise terminal table."""
    lines = [
        f"KyMem Eval — {report.dataset_name}",
        f"Corpus: {report.corpus_active} active, {report.corpus_retired} retired | "
        f"Queries: {report.queries_total} ({report.positive_queries} positive, {report.negative_queries} negative)",
        f"BGE live hybrid: {'yes' if report.bge_available else 'no'} ({report.bge_note})",
        "",
        f"{'Mode':<16} {'R@1':>7} {'R@3':>7} {'MRR':>7} {'FP':>4} {'Ret':>4} {'P50ms':>8} {'P95ms':>8}",
        "-" * 67,
    ]
    for name, m in report.modes.items():
        lines.append(
            f"{name:<16} {m.r_at_1 * 100:>6.1f}% {m.r_at_3 * 100:>6.1f}% "
            f"{m.mrr:>7.4f} {m.fp:>4d} {m.retired_hits:>4d} {m.p50_ms:>8.2f} {m.p95_ms:>8.2f}"
        )

    primary = report.modes.get("hybrid") or report.modes.get("offline_hybrid")
    if primary is not None and primary.by_category:
        lines.extend(["", f"Per-category breakdown ({primary.mode}):"])
        for cat, stats in primary.by_category.items():
            if "fp" in stats:
                lines.append(f"  - {cat:<18} queries={stats['queries']:<2} FP={stats['fp']}")
            else:
                lines.append(
                    f"  - {cat:<18} queries={stats['queries']:<2} "
                    f"R@1={stats['r_at_1'] * 100:5.1f}% R@3={stats['r_at_3'] * 100:5.1f}% MRR={stats['mrr']:.3f}"
                )
    return "\n".join(lines)
