"""Row-level security clearance evaluation engine executed prior to retrieval scoring."""

from __future__ import annotations

from typing import Sequence

from patent_rag_vault.acl_pre_filter.contracts import (
    AclFilterDecision,
    DeniedDocumentRecord,
    DocumentAclRecord,
    ExaminerClearance,
)


def ipc_matches_scopes(doc_ipc: str, scopes: Sequence[str]) -> bool:
    """Return True when a patent IPC code falls inside any permitted examiner scope."""
    normalized_ipc = doc_ipc.strip().upper()
    if not scopes:
        return False
    for raw_scope in scopes:
        scope = raw_scope.strip().upper()
        if not scope:
            continue
        if scope in {"*", "ALL"}:
            return True
        if normalized_ipc.startswith(scope):
            return True
    return False


def department_matches(doc_department: str, examiner_department: str) -> bool:
    """Verify department/group isolation unless the examiner holds cross-department clearance."""
    exm_dept = examiner_department.strip().upper()
    if exm_dept in {"*", "ALL"}:
        return True
    return doc_department.strip().upper() == exm_dept


def evaluate_document_access(
    grant: ExaminerClearance | None,
    document: DocumentAclRecord,
) -> tuple[bool, DeniedDocumentRecord | None]:
    """Evaluate a single patent document against an examiner clearance grant."""
    if grant is None:
        return False, DeniedDocumentRecord(
            doc_id=document.doc_id,
            reason_code="EXAMINER_NOT_GRANTED",
            detail="Examiner has no registered clearance grant",
            doc_security_level=document.security_level,
            doc_department=document.department_code,
            doc_ipc=document.ipc_class,
        )

    if not grant.active:
        return False, DeniedDocumentRecord(
            doc_id=document.doc_id,
            reason_code="EXAMINER_REVOKED",
            detail=f"Clearance grant {grant.grant_id} is inactive or revoked",
            doc_security_level=document.security_level,
            doc_department=document.department_code,
            doc_ipc=document.ipc_class,
        )

    if document.security_level > grant.max_security_level:
        return False, DeniedDocumentRecord(
            doc_id=document.doc_id,
            reason_code="CLEARANCE_INSUFFICIENT",
            detail=(
                f"Document security level {document.security_level} exceeds examiner "
                f"clearance ceiling {grant.max_security_level}"
            ),
            doc_security_level=document.security_level,
            doc_department=document.department_code,
            doc_ipc=document.ipc_class,
        )

    if not department_matches(document.department_code, grant.department_code):
        return False, DeniedDocumentRecord(
            doc_id=document.doc_id,
            reason_code="DEPARTMENT_MISMATCH",
            detail=(
                f"Document department {document.department_code} differs from "
                f"examiner department {grant.department_code}"
            ),
            doc_security_level=document.security_level,
            doc_department=document.department_code,
            doc_ipc=document.ipc_class,
        )

    if not ipc_matches_scopes(document.ipc_class, grant.ipc_scopes):
        return False, DeniedDocumentRecord(
            doc_id=document.doc_id,
            reason_code="IPC_OUT_OF_SCOPE",
            detail=f"Document IPC {document.ipc_class} is outside examiner scopes {list(grant.ipc_scopes)}",
            doc_security_level=document.security_level,
            doc_department=document.department_code,
            doc_ipc=document.ipc_class,
        )

    return True, None


def filter_accessible_documents(
    examiner_id: str,
    grant: ExaminerClearance | None,
    documents: Sequence[DocumentAclRecord],
    acl_epoch: int,
) -> AclFilterDecision:
    """Prune all unauthorized documents BEFORE retrieval scoring or context assembly."""
    ordered_docs = sorted(documents, key=lambda item: item.doc_id)
    permitted: list[str] = []
    denied: list[DeniedDocumentRecord] = []

    for doc in ordered_docs:
        allowed, denied_rec = evaluate_document_access(grant, doc)
        if allowed:
            permitted.append(doc.doc_id)
        elif denied_rec is not None:
            denied.append(denied_rec)

    # Zero-denominator safe access ratio calculation (TRAP-43)
    total_docs = len(ordered_docs)
    access_ratio = (len(permitted) / total_docs) if total_docs > 0 else 0.0

    if grant is None:
        status_code = "EXAMINER_NOT_FOUND"
    elif not grant.active:
        status_code = "EXAMINER_REVOKED"
    elif not permitted:
        status_code = "EMPTY_AFTER_ACL_FILTER"
    else:
        status_code = "PERMITTED"

    return AclFilterDecision(
        examiner_id=examiner_id,
        status_code=status_code,
        acl_epoch=acl_epoch,
        permitted_doc_ids=tuple(permitted),
        denied_records=tuple(denied),
        grant=grant,
        access_ratio=access_ratio,
    )
