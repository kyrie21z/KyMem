# KyMem Recall Evaluation Benchmark

`benchmark_dataset.json` is a fully synthetic, privacy-clean bilingual benchmark designed to measure KyMem's recall quality and negative-sample suppression without referencing any private workspace data.

## Composition

- **Corpus**: 24 active synthetic entries (18 lessons + 6 reference cards) plus 2 retired entries under `## Retired` (which must never be recalled).
- **Queries (48 total)**:
  - `cn_natural` (8): Chinese natural-language troubleshooting queries.
  - `error_signature` (8): Verbatim error codes, shared libs, exceptions, POSIX errno, PCI IDs.
  - `code_identifier` (6): CLI flags, env vars, SQL pragmas, explicit knowledge IDs.
  - `cjk_short` (4): 2-character Chinese short terms (`代理`, `缓存`, `权限`, `幂等`).
  - `bilingual_mixed` (4): Mixed Chinese + English identifier queries.
  - `semantic_paraphrase` (6): Colloquial Chinese paraphrases with minimal/zero keyword overlap (isolates BGE semantic recall lift).
  - `negative_chatter` (6): Irrelevant everyday Chinese/English chatter (`expected_ids = []`).
  - `negative_system` (6): Orchestration callbacks, system notifications, and trivial acknowledgements (`expected_ids = []`).

## Usage

```bash
# Default auto mode: compares legacy baseline, Phase 2 offline (BM25+signature),
# and live BGE hybrid when the local BGE runtime & cached model are available.
kymem eval

# Offline-only deterministic mode (fast, zero external runtime needed)
kymem eval --offline

# Machine-readable JSON report
kymem eval --json
```

## Metrics

- `R@1`: Fraction of positive queries where an expected entry ranks #1.
- `R@3`: Fraction of positive queries where an expected entry appears in top 3.
- `MRR`: Mean Reciprocal Rank across positive queries.
- `FP`: Number of negative queries that produced any false-positive hit (target: `0`).
- `P50 / P95`: Median and 95th-percentile per-query latency in milliseconds.
