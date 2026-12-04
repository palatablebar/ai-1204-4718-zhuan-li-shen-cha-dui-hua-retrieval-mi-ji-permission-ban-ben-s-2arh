"""Patent claims and specification structured clause chunking module."""

from __future__ import annotations

from patent_rag_vault.clause_chunker.contracts import (
    ChunkingReport,
    ClauseChunk,
    ClauseDocumentInput,
    OffsetVerificationResult,
    SentenceSpan,
)
from patent_rag_vault.clause_chunker.service import ClauseChunkerService

__all__ = [
    "ChunkingReport",
    "ClauseChunk",
    "ClauseChunkerService",
    "ClauseDocumentInput",
    "OffsetVerificationResult",
    "SentenceSpan",
]
