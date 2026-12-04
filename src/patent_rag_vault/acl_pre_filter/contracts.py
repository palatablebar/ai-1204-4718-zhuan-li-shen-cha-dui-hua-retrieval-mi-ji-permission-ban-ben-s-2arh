"""Public contracts for pre-retrieval row-level ACL filtering and clearance mutations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SECURITY_LEVEL_LABELS: dict[int, str] = {
    0: "PUBLIC",
    1: "INTERNAL",
    2: "CONFIDENTIAL",
    3: "SECRET",
}


class AclOptimisticLockError(RuntimeError):
    """Raised when an ACL clearance update/revocation presents a stale lock_version (TRAP-26)."""

    def __init__(self, examiner_id: str, expected_version: int, actual_version: int | None) -> None:
        self.examiner_id = examiner_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on ACL for {examiner_id}: "
            f"expected lock_version={expected_version}, actual={actual_version}"
        )


@dataclass(frozen=True)
class ExaminerClearance:
    """Authoritative examiner clearance grant stored in SQLite WAL."""

    grant_id: str
    examiner_id: str
    department_code: str
    max_security_level: int
    ipc_scopes: tuple[str, ...]
    active: bool
    lock_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "examiner_id": self.examiner_id,
            "department_code": self.department_code,
            "max_security_level": self.max_security_level,
            "security_label": SECURITY_LEVEL_LABELS.get(self.max_security_level, "UNKNOWN"),
            "ipc_scopes": list(self.ipc_scopes),
            "active": self.active,
            "lock_version": self.lock_version,
        }


@dataclass(frozen=True)
class DocumentAclRecord:
    """Minimal document security metadata evaluated prior to retrieval scoring."""

    doc_id: str
    department_code: str
    security_level: int
    ipc_class: str


@dataclass(frozen=True)
class DeniedDocumentRecord:
    """Audit entry describing why a patent document was pruned before scoring."""

    doc_id: str
    reason_code: str
    detail: str
    doc_security_level: int
    doc_department: str
    doc_ipc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "doc_security_level": self.doc_security_level,
            "doc_department": self.doc_department,
            "doc_ipc": self.doc_ipc,
        }


@dataclass(frozen=True)
class AclFilterDecision:
    """Pre-retrieval ACL gate outcome with explicit empty-corpus status codes."""

    examiner_id: str
    status_code: str
    acl_epoch: int
    permitted_doc_ids: tuple[str, ...]
    denied_records: tuple[DeniedDocumentRecord, ...]
    grant: ExaminerClearance | None = None
    access_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "examiner_id": self.examiner_id,
            "status_code": self.status_code,
            "acl_epoch": self.acl_epoch,
            "permitted_doc_ids": list(self.permitted_doc_ids),
            "denied_count": len(self.denied_records),
            "denied_records": [rec.to_dict() for rec in self.denied_records],
            "access_ratio": round(self.access_ratio, 6),
            "grant": self.grant.to_dict() if self.grant else None,
        }


@dataclass(frozen=True)
class AclMutationResult:
    """Result of an optimistic-locked examiner ACL update or revocation."""

    examiner_id: str
    action: str
    new_lock_version: int
    new_acl_epoch: int
    purged_cache_entries: int
    tombstone_id: int
    active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "examiner_id": self.examiner_id,
            "action": self.action,
            "new_lock_version": self.new_lock_version,
            "new_acl_epoch": self.new_acl_epoch,
            "purged_cache_entries": self.purged_cache_entries,
            "tombstone_id": self.tombstone_id,
            "active": self.active,
        }
