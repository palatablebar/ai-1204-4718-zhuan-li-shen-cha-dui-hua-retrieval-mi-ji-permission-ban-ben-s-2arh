"""Public contracts for patent edition lifecycle, window overlap, and invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

INACTIVE_EDITION_STATUSES = frozenset({"WITHDRAWN", "INVALIDATED", "SUPERSEDED", "REVOKED"})
ACTIVE_EDITION_STATUSES = frozenset({"ACTIVE", "PUBLISHED", "EXAMINATION_REVISED"})


class WindowOverlapConflict(ValueError):
    """Raised when a new patent edition effective window overlaps an existing live window (TRAP-25)."""

    def __init__(
        self,
        doc_id: str,
        candidate_edition_id: str,
        conflicting_edition_ids: tuple[str, ...],
        overlap_start: str,
        overlap_end: str | None,
    ) -> None:
        self.doc_id = doc_id
        self.candidate_edition_id = candidate_edition_id
        self.conflicting_edition_ids = conflicting_edition_ids
        self.overlap_start = overlap_start
        self.overlap_end = overlap_end
        super().__init__(
            f"Effective window overlap for {doc_id} ({candidate_edition_id}) against "
            f"{list(conflicting_edition_ids)} over [{overlap_start}, {overlap_end or 'INF'})"
        )


class EditionOptimisticLockError(RuntimeError):
    """Raised when edition revision/invalidation carries a stale lock_version (TRAP-26)."""

    def __init__(self, edition_id: str, expected_version: int, actual_version: int | None) -> None:
        self.edition_id = edition_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on edition {edition_id}: "
            f"expected lock_version={expected_version}, actual={actual_version}"
        )


@dataclass(frozen=True)
class EffectiveWindow:
    """Half-open effective time window [effective_from, effective_until) in UTC ISO-8601."""

    effective_from: str
    effective_until: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
        }


@dataclass(frozen=True)
class PatentEditionRecord:
    """Immutable view of a stored patent edition record."""

    edition_id: str
    doc_id: str
    edition_label: str
    effective_from: str
    effective_until: str | None
    status: str
    lock_version: int
    content_sha256: str
    body_text: str
    invalidated_reason: str = ""

    def to_dict(self, include_body: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "edition_id": self.edition_id,
            "doc_id": self.doc_id,
            "edition_label": self.edition_label,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "status": self.status,
            "lock_version": self.lock_version,
            "content_sha256": self.content_sha256,
            "invalidated_reason": self.invalidated_reason,
        }
        if include_body:
            payload["body_text"] = self.body_text
        return payload


@dataclass(frozen=True)
class BlockedEditionRecord:
    """Audit record describing why an edition was intercepted before retrieval."""

    edition_id: str
    doc_id: str
    status: str
    block_reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "edition_id": self.edition_id,
            "doc_id": self.doc_id,
            "status": self.status,
            "block_reason": self.block_reason,
        }


@dataclass(frozen=True)
class ActiveEditionSnapshot:
    """Point-in-time valid editions snapshot plus intercepted invalid/expired editions."""

    as_of: str
    version_epoch: int
    status_code: str
    active_editions: tuple[PatentEditionRecord, ...]
    blocked_editions: tuple[BlockedEditionRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of,
            "version_epoch": self.version_epoch,
            "status_code": self.status_code,
            "active_edition_ids": [ed.edition_id for ed in self.active_editions],
            "blocked_editions": [blk.to_dict() for blk in self.blocked_editions],
        }


@dataclass(frozen=True)
class EditionMutationResult:
    """Result of an edition registration, optimistic-locked revision, or invalidation."""

    edition_id: str
    doc_id: str
    action: str
    status: str
    new_lock_version: int
    new_version_epoch: int
    purged_cache_entries: int
    tombstone_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "doc_id": self.doc_id,
            "action": self.action,
            "status": self.status,
            "new_lock_version": self.new_lock_version,
            "new_version_epoch": self.new_version_epoch,
            "purged_cache_entries": self.purged_cache_entries,
            "tombstone_id": self.tombstone_id,
        }
