"""Public service facade for structured patent clause chunking."""

from __future__ import annotations

from typing import Iterable

from patent_rag_vault.clause_chunker.contracts import (
    ChunkingReport,
    ClaimLineageMap,
    ClauseChunk,
    ClauseDocumentInput,
    OffsetVerificationResult,
)
from patent_rag_vault.clause_chunker.claim_lineage import build_claim_lineage_map
from patent_rag_vault.clause_chunker.parser import (
    chunk_patent_document,
    fold_for_indexing,
    locate_structural_sections,
    verify_chunk_offsets,
)


class ClauseChunkerService:
    """Service orchestrating structured patent chunking and exact offset audits."""

    def __init__(self, max_chunk_chars: int = 260, overlap_sentences: int = 1) -> None:
        self.max_chunk_chars = max(60, int(max_chunk_chars))
        self.overlap_sentences = max(0, int(overlap_sentences))

    def chunk_edition(self, doc: ClauseDocumentInput) -> ChunkingReport:
        """Chunk a single patent edition and verify every character offset."""
        chunks = chunk_patent_document(
            doc=doc,
            max_chunk_chars=self.max_chunk_chars,
            overlap_sentences=self.overlap_sentences,
        )
        verification = verify_chunk_offsets(doc.edition_id, doc.raw_text, chunks)
        if not verification.all_exact:
            raise ValueError(f"Offset integrity check failed: {'; '.join(verification.mismatches)}")
        return ChunkingReport(
            doc_id=doc.doc_id,
            edition_id=doc.edition_id,
            chunks=chunks,
            verification=verification,
        )

    def chunk_corpus(self, docs: Iterable[ClauseDocumentInput]) -> list[ClauseChunk]:
        """Chunk multiple patent editions deterministically sorted by doc_id and edition_id."""
        ordered_docs = sorted(docs, key=lambda item: (item.doc_id, item.edition_id))
        all_chunks: list[ClauseChunk] = []
        for doc in ordered_docs:
            report = self.chunk_edition(doc)
            all_chunks.extend(report.chunks)
        return all_chunks

    def audit_offsets(
        self,
        edition_id: str,
        raw_text: str,
        chunks: Iterable[ClauseChunk],
    ) -> OffsetVerificationResult:
        """Audit existing chunks against authoritative edition text."""
        return verify_chunk_offsets(edition_id, raw_text, chunks)

    def normalize_query_text(self, text: str) -> str:
        """Apply the same non-destructive index folding to query strings."""
        return fold_for_indexing(text)

    def parse_claim_lineage(self, doc: ClauseDocumentInput) -> ClaimLineageMap:
        """Parse the 主从权项 dependency graph and root independent claim for one edition."""
        doc.validate()
        sections = locate_structural_sections(doc.raw_text)
        return build_claim_lineage_map(doc.edition_id, doc.raw_text, sections)
