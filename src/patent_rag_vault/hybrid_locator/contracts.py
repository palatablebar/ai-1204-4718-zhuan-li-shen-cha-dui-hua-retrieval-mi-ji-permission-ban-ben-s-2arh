"""Public contracts for dual-path hybrid retrieval, fusion config, and safe metrics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from patent_rag_vault.clause_chunker.contracts import ClaimLineageAnchor


@dataclass(frozen=True)
class HybridSearchConfig:
    """Configuration for BM25, sparse vector scoring, and scale-invariant fusion."""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    lexical_weight: float = 0.55
    vector_weight: float = 0.45
    quantile_blend: float = 0.25
    top_k: int = 5
    lexical_scale_multiplier: float = 1.0
    vector_scale_multiplier: float = 1.0
    # TRAP-55: lineage bridge lets dependent-claim ranking inherit the linked independent
    # claim's core-feature signal at a discounted weight, WITHOUT merging parent text into
    # the dependent chunk's own BM25/vector statistics (which would dilute its precision).
    lineage_bridge_enabled: bool = True
    lineage_bridge_weight: float = 0.35

    def digest(self) -> str:
        canonical = json.dumps(
            {
                "bm25_k1": round(self.bm25_k1, 6),
                "bm25_b": round(self.bm25_b, 6),
                "rrf_k": int(self.rrf_k),
                "lexical_weight": round(self.lexical_weight, 6),
                "vector_weight": round(self.vector_weight, 6),
                "quantile_blend": round(self.quantile_blend, 6),
                "top_k": int(self.top_k),
                "lineage_bridge_enabled": bool(self.lineage_bridge_enabled),
                "lineage_bridge_weight": round(self.lineage_bridge_weight, 6),
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class HybridSearchRequest:
    """Retrieval request bound to an examiner identity, rewritten query, and as-of timestamp."""

    examiner_id: str
    query_text: str
    query_digest: str
    as_of: str
    ipc_hints: tuple[str, ...] = field(default_factory=tuple)
    use_cache: bool = True


@dataclass(frozen=True)
class RetrievedChunkHit:
    """Single ranked evidence chunk with separate lexical, vector, and fused scores."""

    rank: int
    chunk_id: str
    doc_id: str
    edition_id: str
    section_kind: str
    section_label: str
    char_start: int
    char_end: int
    verbatim_text: str
    ipc_class: str
    security_level: int
    bm25_score: float
    vector_score: float
    rrf_score: float
    quantile_score: float
    fused_score: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    # TRAP-55: claim dependency lineage carried from M1 chunking into hits so the grounding
    # layer can attach upstream parent independent claims without re-parsing or truncation.
    claim_number: int | None = None
    parent_claim_numbers: tuple[int, ...] = field(default_factory=tuple)
    root_claim_number: int | None = None
    claim_lineage_depth: int = 0
    lineage_anchors: tuple[ClaimLineageAnchor, ...] = field(default_factory=tuple)
    lineage_matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "edition_id": self.edition_id,
            "section_kind": self.section_kind,
            "section_label": self.section_label,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "verbatim_text": self.verbatim_text,
            "ipc_class": self.ipc_class,
            "security_level": self.security_level,
            "bm25_score": round(self.bm25_score, 6),
            "vector_score": round(self.vector_score, 6),
            "rrf_score": round(self.rrf_score, 6),
            "quantile_score": round(self.quantile_score, 6),
            "fused_score": round(self.fused_score, 6),
            "matched_terms": list(self.matched_terms),
            "claim_number": self.claim_number,
            "parent_claim_numbers": list(self.parent_claim_numbers),
            "root_claim_number": self.root_claim_number,
            "claim_lineage_depth": self.claim_lineage_depth,
            "lineage_anchors": [anchor.to_dict() for anchor in self.lineage_anchors],
            "lineage_matched_terms": list(self.lineage_matched_terms),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrievedChunkHit:
        return cls(
            rank=int(data["rank"]),
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            edition_id=str(data["edition_id"]),
            section_kind=str(data["section_kind"]),
            section_label=str(data["section_label"]),
            char_start=int(data["char_start"]),
            char_end=int(data["char_end"]),
            verbatim_text=str(data["verbatim_text"]),
            ipc_class=str(data["ipc_class"]),
            security_level=int(data["security_level"]),
            bm25_score=float(data["bm25_score"]),
            vector_score=float(data["vector_score"]),
            rrf_score=float(data["rrf_score"]),
            quantile_score=float(data["quantile_score"]),
            fused_score=float(data["fused_score"]),
            matched_terms=tuple(str(t) for t in data.get("matched_terms", [])),
            claim_number=(
                int(data["claim_number"]) if data.get("claim_number") is not None else None
            ),
            parent_claim_numbers=tuple(int(t) for t in data.get("parent_claim_numbers", [])),
            root_claim_number=(
                int(data["root_claim_number"])
                if data.get("root_claim_number") is not None
                else None
            ),
            claim_lineage_depth=int(data.get("claim_lineage_depth", 0) or 0),
            lineage_anchors=tuple(
                ClaimLineageAnchor.from_dict(item)
                for item in data.get("lineage_anchors", [])
                if isinstance(item, dict)
            ),
            lineage_matched_terms=tuple(
                str(t) for t in data.get("lineage_matched_terms", [])
            ),
        )


@dataclass(frozen=True)
class RetrievalMetrics:
    """Zero-division safe offline retrieval quality metrics (TRAP-43)."""

    status_code: str
    k: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "k": self.k,
            "precision_at_k": round(self.precision_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "mrr": round(self.mrr, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
        }


@dataclass(frozen=True)
class HybridSearchResult:
    """Complete hybrid retrieval response with explicit status, epochs, and cache audit."""

    examiner_id: str
    query_text: str
    status_code: str
    cache_status: str
    acl_epoch: int
    version_epoch: int
    permitted_doc_count: int
    active_edition_count: int
    candidate_chunk_count: int
    hits: tuple[RetrievedChunkHit, ...]
    denied_doc_ids: tuple[str, ...] = field(default_factory=tuple)
    blocked_edition_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "examiner_id": self.examiner_id,
            "query_text": self.query_text,
            "status_code": self.status_code,
            "cache_status": self.cache_status,
            "acl_epoch": self.acl_epoch,
            "version_epoch": self.version_epoch,
            "permitted_doc_count": self.permitted_doc_count,
            "active_edition_count": self.active_edition_count,
            "candidate_chunk_count": self.candidate_chunk_count,
            "denied_doc_ids": list(self.denied_doc_ids),
            "blocked_edition_ids": list(self.blocked_edition_ids),
            "hits": [hit.to_dict() for hit in self.hits],
        }
