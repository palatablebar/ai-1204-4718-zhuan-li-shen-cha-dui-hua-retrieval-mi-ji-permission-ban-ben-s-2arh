"""Pre-retrieval patent security clearance and department row-level ACL filter module."""

from __future__ import annotations

from patent_rag_vault.acl_pre_filter.contracts import (
    AclFilterDecision,
    AclMutationResult,
    AclOptimisticLockError,
    DeniedDocumentRecord,
    DocumentAclRecord,
    ExaminerClearance,
)
from patent_rag_vault.acl_pre_filter.service import AclPreFilterService

__all__ = [
    "AclFilterDecision",
    "AclMutationResult",
    "AclOptimisticLockError",
    "AclPreFilterService",
    "DeniedDocumentRecord",
    "DocumentAclRecord",
    "ExaminerClearance",
]
