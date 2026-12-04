"""Public contracts for full-pipeline patent examination tribunal receipts and audits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from patent_rag_vault.turn_rewriter.contracts import DialogueTurn


@dataclass(frozen=True)
class TribunalQueryRequest:
    """End-to-end multi-turn patent examination question submitted to the RAG tribunal."""

    session_id: str
    examiner_id: str
    current_query: str
    as_of: str
    history: tuple[DialogueTurn, ...] = field(default_factory=tuple)
    turn_index: int = 1
    use_cache: bool = True

    def validate(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must not be empty")
        if not self.examiner_id.strip():
            raise ValueError("examiner_id must not be empty")
        if not self.as_of.strip():
            raise ValueError("as_of timestamp must not be empty")


@dataclass(frozen=True)
class TribunalReceipt:
    """Immutable auditable examination answer receipt persisted in SQLite WAL."""

    receipt_id: str
    session_id: str
    examiner_id: str
    turn_index: int
    as_of: str
    original_query: str
    rewritten_query: str
    coreference_applied: bool
    acl_status: str
    retrieval_status: str
    cache_status: str
    answer_status: str
    answer_text: str
    refusal_reason: str
    acl_epoch: int
    version_epoch: int
    raw_confidence: float
    calibrated_confidence: float
    term_coverage: float
    all_offsets_verified: bool
    citations: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    hits: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    denied_docs: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    blocked_editions: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    # TRAP-55: 主从权项溯源链（dependent primary -> direct parent -> root independent claim）.
    lineage_links: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "session_id": self.session_id,
            "examiner_id": self.examiner_id,
            "turn_index": self.turn_index,
            "as_of": self.as_of,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "coreference_applied": self.coreference_applied,
            "acl_status": self.acl_status,
            "retrieval_status": self.retrieval_status,
            "cache_status": self.cache_status,
            "answer_status": self.answer_status,
            "answer_text": self.answer_text,
            "refusal_reason": self.refusal_reason,
            "acl_epoch": self.acl_epoch,
            "version_epoch": self.version_epoch,
            "raw_confidence": round(self.raw_confidence, 6),
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "term_coverage": round(self.term_coverage, 6),
            "all_offsets_verified": self.all_offsets_verified,
            "citations": list(self.citations),
            "hits": list(self.hits),
            "denied_docs": list(self.denied_docs),
            "blocked_editions": list(self.blocked_editions),
            "lineage_links": list(self.lineage_links),
        }


@dataclass(frozen=True)
class PropagationActionReport:
    """Cross-module state mutation and cache invalidation propagation report."""

    action_type: str
    target_id: str
    new_lock_version: int
    acl_epoch: int
    version_epoch: int
    purged_cache_entries: int
    tombstone_id: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "target_id": self.target_id,
            "new_lock_version": self.new_lock_version,
            "acl_epoch": self.acl_epoch,
            "version_epoch": self.version_epoch,
            "purged_cache_entries": self.purged_cache_entries,
            "tombstone_id": self.tombstone_id,
            "status": self.status,
        }


@dataclass(frozen=True)
class TribunalAuditSummary:
    """Aggregated compliance and provenance metrics across persisted tribunal receipts."""

    status_code: str
    total_receipts: int
    grounded_count: int
    refused_count: int
    refusal_rate: float
    cache_hit_count: int
    stale_cache_rejected_count: int
    total_acl_denials: int
    total_tombstones: int
    acl_epoch: int
    version_epoch: int
    offset_verification_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "total_receipts": self.total_receipts,
            "grounded_count": self.grounded_count,
            "refused_count": self.refused_count,
            "refusal_rate": round(self.refusal_rate, 6),
            "cache_hit_count": self.cache_hit_count,
            "stale_cache_rejected_count": self.stale_cache_rejected_count,
            "total_acl_denials": self.total_acl_denials,
            "total_tombstones": self.total_tombstones,
            "acl_epoch": self.acl_epoch,
            "version_epoch": self.version_epoch,
            "offset_verification_rate": round(self.offset_verification_rate, 6),
        }
