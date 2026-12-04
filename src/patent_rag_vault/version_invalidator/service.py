"""SQLite WAL service for edition window guards, optimistic locks, and cache invalidation."""

from __future__ import annotations

from typing import Sequence

from patent_rag_vault.core.vault_db import VaultDB, utc_now_iso
from patent_rag_vault.version_invalidator.contracts import (
    ActiveEditionSnapshot,
    EditionMutationResult,
    EditionOptimisticLockError,
    EffectiveWindow,
    PatentEditionRecord,
)
from patent_rag_vault.version_invalidator.edition_ledger import (
    detect_window_overlaps,
    evaluate_editions_at_timestamp,
    validate_window_bounds,
)


class VersionInvalidatorService:
    """Enforces effective-window non-overlap, optimistic locks, and live edition invalidation."""

    def __init__(self, vault_db: VaultDB) -> None:
        self.vault_db = vault_db

    @staticmethod
    def _row_to_record(row: dict[str, object]) -> PatentEditionRecord:
        return PatentEditionRecord(
            edition_id=str(row["edition_id"]),
            doc_id=str(row["doc_id"]),
            edition_label=str(row["edition_label"]),
            effective_from=str(row["effective_from"]),
            effective_until=str(row["effective_until"]) if row["effective_until"] is not None else None,
            status=str(row["status"]),
            lock_version=int(row["lock_version"]),
            content_sha256=str(row["content_sha256"]),
            body_text=str(row["body_text"]),
            invalidated_reason=str(row.get("invalidated_reason", "")),
        )

    def get_edition(self, edition_id: str) -> PatentEditionRecord | None:
        row = self.vault_db.get_edition(edition_id)
        return self._row_to_record(row) if row is not None else None

    def list_doc_editions(self, doc_id: str) -> tuple[PatentEditionRecord, ...]:
        return tuple(self._row_to_record(row) for row in self.vault_db.list_editions(doc_id=doc_id))

    def register_edition(
        self,
        *,
        doc_id: str,
        edition_id: str,
        edition_label: str,
        effective_from: str,
        effective_until: str | None,
        body_text: str,
        status: str = "ACTIVE",
        supersede_edition_id: str | None = None,
        supersede_expected_lock_version: int | None = None,
    ) -> EditionMutationResult:
        """Register a patent edition after checking effective window overlap (TRAP-25)."""
        candidate_window = EffectiveWindow(effective_from=effective_from, effective_until=effective_until)
        validate_window_bounds(candidate_window)

        existing = self.list_doc_editions(doc_id)
        ignore_ids = {supersede_edition_id} if supersede_edition_id else set()
        conflict = detect_window_overlaps(
            doc_id=doc_id,
            candidate_edition_id=edition_id,
            candidate_window=candidate_window,
            existing_editions=existing,
            ignore_edition_ids=ignore_ids,
        )
        if conflict is not None:
            raise conflict

        if supersede_edition_id is not None:
            if supersede_expected_lock_version is None:
                raise ValueError("supersede_expected_lock_version is required when superseding an edition")
            ok, latest = self.vault_db.update_edition_with_lock(
                edition_id=supersede_edition_id,
                expected_lock_version=supersede_expected_lock_version,
                status="SUPERSEDED",
                effective_until=effective_from,
                update_effective_until=True,
                invalidated_reason=f"Superseded by {edition_id}",
            )
            if not ok:
                actual = int(latest["lock_version"]) if latest is not None else None
                raise EditionOptimisticLockError(
                    supersede_edition_id, supersede_expected_lock_version, actual
                )

        self.vault_db.insert_edition(
            edition_id=edition_id,
            doc_id=doc_id,
            edition_label=edition_label,
            effective_from=effective_from,
            effective_until=effective_until,
            status=status,
            body_text=body_text,
            lock_version=1,
        )
        new_version_epoch = self.vault_db.bump_epoch("version_epoch")
        tombstone_id = self.vault_db.record_tombstone(
            target_type="EDITION_REGISTERED",
            target_id=edition_id,
            doc_id=doc_id,
            reason=f"Registered edition {edition_label}",
            lock_version=1,
            epoch=new_version_epoch,
        )
        purged = self.vault_db.purge_stale_cache(min_version_epoch=new_version_epoch)
        return EditionMutationResult(
            edition_id=edition_id,
            doc_id=doc_id,
            action="REGISTERED",
            status=status,
            new_lock_version=1,
            new_version_epoch=new_version_epoch,
            purged_cache_entries=purged,
            tombstone_id=tombstone_id,
        )

    def revise_edition(
        self,
        edition_id: str,
        expected_lock_version: int,
        new_body_text: str,
        reason: str = "substantive_examination_revision",
    ) -> EditionMutationResult:
        """Commit an examination revision guarded by optimistic locking (TRAP-26, TRAP-54)."""
        ok, row = self.vault_db.update_edition_with_lock(
            edition_id=edition_id,
            expected_lock_version=expected_lock_version,
            body_text=new_body_text,
        )
        if not ok:
            actual = int(row["lock_version"]) if row is not None else None
            raise EditionOptimisticLockError(edition_id, expected_lock_version, actual)
        assert row is not None
        new_version_epoch = self.vault_db.bump_epoch("version_epoch")
        tombstone_id = self.vault_db.record_tombstone(
            target_type="EDITION_REVISED",
            target_id=edition_id,
            doc_id=str(row["doc_id"]),
            reason=reason,
            lock_version=int(row["lock_version"]),
            epoch=new_version_epoch,
        )
        purged = self.vault_db.purge_stale_cache(min_version_epoch=new_version_epoch)
        return EditionMutationResult(
            edition_id=edition_id,
            doc_id=str(row["doc_id"]),
            action="REVISED",
            status=str(row["status"]),
            new_lock_version=int(row["lock_version"]),
            new_version_epoch=new_version_epoch,
            purged_cache_entries=purged,
            tombstone_id=tombstone_id,
        )

    def invalidate_edition(
        self,
        edition_id: str,
        expected_lock_version: int,
        reason: str = "edition_withdrawn_or_invalidated",
        target_status: str = "INVALIDATED",
    ) -> EditionMutationResult:
        """Mark an edition invalidated/withdrawn with optimistic lock and cache purge (TRAP-26, TRAP-54)."""
        if target_status.upper() not in {"INVALIDATED", "WITHDRAWN", "SUPERSEDED", "REVOKED"}:
            raise ValueError(f"Unsupported invalidation target_status: {target_status}")
        ok, row = self.vault_db.update_edition_with_lock(
            edition_id=edition_id,
            expected_lock_version=expected_lock_version,
            status=target_status.upper(),
            invalidated_reason=reason,
        )
        if not ok:
            actual = int(row["lock_version"]) if row is not None else None
            raise EditionOptimisticLockError(edition_id, expected_lock_version, actual)
        assert row is not None
        new_version_epoch = self.vault_db.bump_epoch("version_epoch")
        tombstone_id = self.vault_db.record_tombstone(
            target_type="EDITION_INVALIDATED",
            target_id=edition_id,
            doc_id=str(row["doc_id"]),
            reason=reason,
            lock_version=int(row["lock_version"]),
            epoch=new_version_epoch,
        )
        purged = self.vault_db.purge_stale_cache(min_version_epoch=new_version_epoch)
        return EditionMutationResult(
            edition_id=edition_id,
            doc_id=str(row["doc_id"]),
            action="INVALIDATED",
            status=str(row["status"]),
            new_lock_version=int(row["lock_version"]),
            new_version_epoch=new_version_epoch,
            purged_cache_entries=purged,
            tombstone_id=tombstone_id,
        )

    def resolve_active_editions(
        self,
        permitted_doc_ids: Sequence[str],
        as_of: str | None = None,
    ) -> ActiveEditionSnapshot:
        """Resolve only live, non-invalidated editions effective at as_of timestamp."""
        probe_time = as_of or utc_now_iso()
        _, version_epoch = self.vault_db.get_epochs()
        if not permitted_doc_ids:
            return ActiveEditionSnapshot(
                as_of=probe_time,
                version_epoch=version_epoch,
                status_code="NO_PERMITTED_DOCS",
                active_editions=(),
                blocked_editions=(),
            )

        permitted_set = set(permitted_doc_ids)
        rows = [
            row
            for row in self.vault_db.list_editions()
            if str(row["doc_id"]) in permitted_set
        ]
        records = [self._row_to_record(row) for row in rows]
        active, blocked = evaluate_editions_at_timestamp(records, probe_time)
        status_code = "ACTIVE_EDITIONS_FOUND" if active else "NO_ACTIVE_EDITIONS"
        return ActiveEditionSnapshot(
            as_of=probe_time,
            version_epoch=version_epoch,
            status_code=status_code,
            active_editions=active,
            blocked_editions=blocked,
        )
