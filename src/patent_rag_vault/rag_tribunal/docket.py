"""Provenance receipt builder and zero-division safe tribunal docket aggregator."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

from patent_rag_vault.rag_tribunal.contracts import (
    TribunalAuditSummary,
    TribunalReceipt,
)


def compute_receipt_id(
    session_id: str,
    examiner_id: str,
    turn_index: int,
    query_digest: str,
    acl_epoch: int,
    version_epoch: int,
    as_of: str,
) -> str:
    """Generate a deterministic provenance receipt ID tied to query and epoch lineage."""
    raw = (
        f"{session_id}|{examiner_id}|{turn_index}|{query_digest}|"
        f"acl={acl_epoch}|ver={version_epoch}|{as_of}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()
    return f"RCP-{digest}"


def extract_comparable_signature(receipt: TribunalReceipt) -> dict[str, Any]:
    """Extract the deterministic ranking and grounding signature for batch invariance checks."""
    return {
        "rewritten_query": receipt.rewritten_query,
        "acl_status": receipt.acl_status,
        "retrieval_status": receipt.retrieval_status,
        "answer_status": receipt.answer_status,
        "calibrated_confidence": round(receipt.calibrated_confidence, 6),
        "term_coverage": round(receipt.term_coverage, 6),
        "hits": [
            (
                h["rank"],
                h["chunk_id"],
                h["doc_id"],
                h["edition_id"],
                round(float(h["fused_score"]), 6),
                round(float(h["bm25_score"]), 6),
                round(float(h["vector_score"]), 6),
            )
            for h in receipt.hits
        ],
        "citations": [
            (c["citation_tag"], c["char_start"], c["char_end"], c["offset_verified"])
            for c in receipt.citations
        ],
        "lineage_links": [
            (
                link.get("primary_chunk_id"),
                link.get("primary_claim_number"),
                tuple(
                    (item.get("claim_number"), item.get("chunk_id"), item.get("lineage_role"))
                    for item in link.get("ancestors", ())
                ),
            )
            for link in receipt.lineage_links
        ],
    }


def build_audit_summary(
    receipt_rows: Sequence[dict[str, Any]],
    tombstone_rows: Sequence[dict[str, Any]],
    acl_epoch: int,
    version_epoch: int,
) -> TribunalAuditSummary:
    """Aggregate docket compliance metrics with strict zero-denominator guards (TRAP-43)."""
    total = len(receipt_rows)
    if total == 0:
        return TribunalAuditSummary(
            status_code="EMPTY_DOCKET",
            total_receipts=0,
            grounded_count=0,
            refused_count=0,
            refusal_rate=0.0,
            cache_hit_count=0,
            stale_cache_rejected_count=0,
            total_acl_denials=0,
            total_tombstones=len(tombstone_rows),
            acl_epoch=acl_epoch,
            version_epoch=version_epoch,
            offset_verification_rate=0.0,
        )

    grounded = 0
    refused = 0
    cache_hits = 0
    stale_rejected = 0
    acl_denials = 0
    verified_citations = 0
    total_citations = 0

    for row in receipt_rows:
        answer_status = str(row.get("answer_status", ""))
        if answer_status == "GROUNDED_ANSWER":
            grounded += 1
        elif answer_status.startswith("REFUSED"):
            refused += 1

        payload = row.get("payload") or {}
        cache_status = str(payload.get("cache_status", ""))
        if cache_status == "HIT":
            cache_hits += 1
        elif cache_status == "STALE_REJECTED":
            stale_rejected += 1

        blocked = row.get("blocked_docs") or []
        acl_denials += len(blocked)

        citations = row.get("citations") or []
        for cit in citations:
            total_citations += 1
            if bool(cit.get("offset_verified", False)):
                verified_citations += 1

    refusal_rate = refused / total
    offset_rate = (verified_citations / total_citations) if total_citations > 0 else 1.0

    return TribunalAuditSummary(
        status_code="OK",
        total_receipts=total,
        grounded_count=grounded,
        refused_count=refused,
        refusal_rate=refusal_rate,
        cache_hit_count=cache_hits,
        stale_cache_rejected_count=stale_rejected,
        total_acl_denials=acl_denials,
        total_tombstones=len(tombstone_rows),
        acl_epoch=acl_epoch,
        version_epoch=version_epoch,
        offset_verification_rate=offset_rate,
    )
