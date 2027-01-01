"""Pure content-hash peer reconciliation state machine (no timestamp winners, no deletion propagation)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

DecisionKind = Literal[
    "noop",
    "copy",
    "conflict",
    "deletion-held",
]


@dataclass(frozen=True, slots=True)
class PeerDecision:
    """Deterministic reconciliation decision for a single document across active peers."""

    action: DecisionKind
    source: str | None = None
    targets: tuple[str, ...] = ()
    reason: str = ""


def decide_peer_action(
    observed: Mapping[str, str | None],
    baseline: str | None,
    sides: Sequence[str],
    *,
    force_keep: str | None = None,
) -> PeerDecision:
    """Compute a deterministic sync action purely from content SHA-256 hashes and last consensus baseline."""
    active = tuple(sides)
    if not active:
        return PeerDecision(action="noop", reason="no active sides")

    if force_keep is not None:
        if force_keep not in active:
            raise ValueError(f"Unknown force_keep side: {force_keep}")
        src_hash = observed.get(force_keep)
        if src_hash is None:
            return PeerDecision(
                action="deletion-held",
                reason=f"requested side '{force_keep}' is missing",
            )
        targets = tuple(s for s in active if s != force_keep and observed.get(s) != src_hash)
        if not targets:
            return PeerDecision(action="noop", reason="already aligned with force_keep")
        return PeerDecision(
            action="copy",
            source=force_keep,
            targets=targets,
            reason=f"forced keep={force_keep}",
        )

    present = {s: h for s in active if (h := observed.get(s)) is not None}
    missing = tuple(s for s in active if observed.get(s) is None)

    if not present:
        return PeerDecision(action="noop", reason="absent everywhere")

    unique_hashes = set(present.values())

    # If a side is missing after a prior consensus baseline, hold deletion instead of propagating it.
    if missing and baseline is not None:
        return PeerDecision(
            action="deletion-held",
            reason=f"missing on {', '.join(missing)} after baseline",
        )

    # All sides present and identical.
    if not missing and len(unique_hashes) == 1:
        return PeerDecision(action="noop", reason="in sync")

    # Brand-new document (no baseline yet): propagate if all present copies agree.
    if baseline is None:
        if len(unique_hashes) == 1:
            winner = next(s for s in active if s in present)
            return PeerDecision(
                action="copy",
                source=winner,
                targets=missing,
                reason="new document propagated",
            )
        return PeerDecision(
            action="conflict",
            reason="divergent copies with no prior baseline",
        )

    # Baseline exists and all sides are present: find which sides changed from baseline.
    changed = [s for s in active if present[s] != baseline]
    unchanged = [s for s in active if present[s] == baseline]
    if not changed:
        return PeerDecision(action="noop", reason="matches baseline")

    changed_hashes = {present[s] for s in changed}
    if len(changed_hashes) == 1:
        winner = changed[0]
        targets = tuple(unchanged)
        if not targets:
            return PeerDecision(action="noop", reason="all sides converged to same new hash")
        return PeerDecision(
            action="copy",
            source=winner,
            targets=targets,
            reason=f"updated on {winner}",
        )

    return PeerDecision(
        action="conflict",
        reason="divergent edits from baseline",
    )
