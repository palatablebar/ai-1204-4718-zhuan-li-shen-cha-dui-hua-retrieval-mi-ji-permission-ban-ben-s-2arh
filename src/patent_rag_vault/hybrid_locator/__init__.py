"""Dual-path BM25 + sparse feature vector hybrid retrieval with RRF/quantile fusion."""

from __future__ import annotations

from patent_rag_vault.hybrid_locator.contracts import (
    HybridSearchConfig,
    HybridSearchRequest,
    HybridSearchResult,
    RetrievalMetrics,
    RetrievedChunkHit,
)
from patent_rag_vault.hybrid_locator.service import HybridLocatorService

__all__ = [
    "HybridLocatorService",
    "HybridSearchConfig",
    "HybridSearchRequest",
    "HybridSearchResult",
    "RetrievalMetrics",
    "RetrievedChunkHit",
]
