"""Patent claims and specification structured clause chunking module."""

from __future__ import annotations

from patent_rag_vault.clause_chunker.claim_lineage import (
    build_claim_lineage_map,
    claim_number_from_label,
    enrich_chunks_with_lineage,
    extract_parent_claim_numbers,
)
from patent_rag_vault.clause_chunker.contracts import (
    ChunkingReport,
    ClaimLineageAnchor,
    ClaimLineageMap,
    ClaimLineageNode,
    ClauseChunk,
    ClauseDocumentInput,
    OffsetVerificationResult,
    SentenceSpan,
)
from patent_rag_vault.clause_chunker.service import ClauseChunkerService

__all__ = [
    "ChunkingReport",
    "ClaimLineageAnchor",
    "ClaimLineageMap",
    "ClaimLineageNode",
    "ClauseChunk",
    "ClauseChunkerService",
    "ClauseDocumentInput",
    "OffsetVerificationResult",
    "SentenceSpan",
    "build_claim_lineage_map",
    "claim_number_from_label",
    "enrich_chunks_with_lineage",
    "extract_parent_claim_numbers",
]
