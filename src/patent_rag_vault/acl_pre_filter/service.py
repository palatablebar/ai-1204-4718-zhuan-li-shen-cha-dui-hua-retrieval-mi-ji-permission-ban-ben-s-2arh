"""SQLite-backed ACL pre-filter service with optimistic locking and epoch propagation."""

from __future__ import annotations

from patent_rag_vault.acl_pre_filter.clearance_gate import filter_accessible_documents
from patent_rag_vault.acl_pre_filter.contracts import (
    AclFilterDecision,
    AclMutationResult,
    AclOptimisticLockError,
    DocumentAclRecord,
    ExaminerClearance,
)
from patent_rag_vault.core.vault_db import VaultDB


class AclPreFilterService:
    """Manages examiner clearances and enforces mandatory pre-retrieval ACL pruning."""

    def __init__(self, vault_db: VaultDB) -> None:
        self.vault_db = vault_db

    def get_examiner_clearance(self, examiner_id: str) -> ExaminerClearance | None:
        """Load the live examiner clearance record from SQLite WAL."""
        row = self.vault_db.get_acl_grant(examiner_id)
        if row is None:
            return None
        return ExaminerClearance(
            grant_id=str(row["grant_id"]),
            examiner_id=str(row["examiner_id"]),
            department_code=str(row["department_code"]),
            max_security_level=int(row["max_security_level"]),
            ipc_scopes=tuple(str(item) for item in row["ipc_scopes"]),
            active=bool(row["active"]),
            lock_version=int(row["lock_version"]),
        )

    def pre_filter_documents(
        self,
        examiner_id: str,
        candidate_doc_ids: list[str] | tuple[str, ...] | None = None,
    ) -> AclFilterDecision:
        """Evaluate every candidate patent document against live examiner clearance."""
        acl_epoch, _ = self.vault_db.get_epochs()
        grant = self.get_examiner_clearance(examiner_id)
        doc_rows = self.vault_db.list_documents()
        if candidate_doc_ids is not None:
            allowed_set = set(candidate_doc_ids)
            doc_rows = [row for row in doc_rows if str(row["doc_id"]) in allowed_set]

        records = [
            DocumentAclRecord(
                doc_id=str(row["doc_id"]),
                department_code=str(row["department_code"]),
                security_level=int(row["security_level"]),
                ipc_class=str(row["ipc_class"]),
            )
            for row in doc_rows
        ]
        return filter_accessible_documents(
            examiner_id=examiner_id,
            grant=grant,
            documents=records,
            acl_epoch=acl_epoch,
        )

    def update_clearance(
        self,
        examiner_id: str,
        expected_lock_version: int,
        *,
        department_code: str | None = None,
        max_security_level: int | None = None,
        ipc_scopes: list[str] | None = None,
        active: bool | None = None,
        reason: str = "clearance_policy_update",
    ) -> AclMutationResult:
        """Update examiner clearance using optimistic lock verification (TRAP-26, TRAP-54)."""
        updated, row = self.vault_db.update_acl_grant_with_lock(
            examiner_id=examiner_id,
            expected_lock_version=expected_lock_version,
            department_code=department_code,
            max_security_level=max_security_level,
            ipc_scopes=ipc_scopes,
            active=active,
        )
        if not updated:
            actual = int(row["lock_version"]) if row is not None else None
            raise AclOptimisticLockError(examiner_id, expected_lock_version, actual)

        assert row is not None
        new_acl_epoch = self.vault_db.bump_epoch("acl_epoch")
        tombstone_id = self.vault_db.record_tombstone(
            target_type="ACL_GRANT",
            target_id=examiner_id,
            doc_id="",
            reason=reason,
            lock_version=int(row["lock_version"]),
            epoch=new_acl_epoch,
        )
        purged = self.vault_db.purge_stale_cache(
            min_acl_epoch=new_acl_epoch,
            examiner_id=examiner_id,
        )
        return AclMutationResult(
            examiner_id=examiner_id,
            action="UPDATED" if bool(row["active"]) else "REVOKED",
            new_lock_version=int(row["lock_version"]),
            new_acl_epoch=new_acl_epoch,
            purged_cache_entries=purged,
            tombstone_id=tombstone_id,
            active=bool(row["active"]),
        )

    def revoke_clearance(
        self,
        examiner_id: str,
        expected_lock_version: int,
        reason: str = "examiner_clearance_revoked",
    ) -> AclMutationResult:
        """Revoke an examiner's clearance with optimistic locking and immediate cache purge."""
        return self.update_clearance(
            examiner_id=examiner_id,
            expected_lock_version=expected_lock_version,
            active=False,
            reason=reason,
        )
