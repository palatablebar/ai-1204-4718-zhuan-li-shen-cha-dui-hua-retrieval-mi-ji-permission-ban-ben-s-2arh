"""Public data contracts for patent clause chunking and character-offset tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClauseDocumentInput:
    """Authoritative patent edition text submitted for structured chunking."""

    doc_id: str
    edition_id: str
    title: str
    ipc_class: str
    department_code: str
    security_level: int
    raw_text: str

    def validate(self) -> None:
        if not self.doc_id.strip():
            raise ValueError("doc_id must not be empty")
        if not self.edition_id.strip():
            raise ValueError("edition_id must not be empty")
        if self.raw_text is None:
            raise ValueError("raw_text must not be None")


@dataclass(frozen=True)
class SentenceSpan:
    """Exact codepoint slice [char_start, char_end) of a sentence in raw_text."""

    sentence_index: int
    char_start: int
    char_end: int
    verbatim_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_index": self.sentence_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "verbatim_text": self.verbatim_text,
        }


@dataclass(frozen=True)
class ClaimLineageAnchor:
    """Exact-offset anchor to an ancestor claim (direct parent / root independent claim).

    The anchor always points at a canonical chunk of the linked claim inside the SAME
    edition raw text, so ``raw_text[char_start:char_end] == excerpt`` remains verifiable
    (TRAP-55: 主从权项溯源完整与原文偏移不漂移).
    """

    claim_number: int
    chunk_id: str
    char_start: int
    char_end: int
    excerpt: str
    relation: str = "ANCESTOR_CHAIN"  # DIRECT_PARENT / ROOT_INDEPENDENT / ANCESTOR_CHAIN

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_number": self.claim_number,
            "chunk_id": self.chunk_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "excerpt": self.excerpt,
            "relation": self.relation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClaimLineageAnchor":
        return cls(
            claim_number=int(data["claim_number"]),
            chunk_id=str(data["chunk_id"]),
            char_start=int(data["char_start"]),
            char_end=int(data["char_end"]),
            excerpt=str(data["excerpt"]),
            relation=str(data.get("relation", "ANCESTOR_CHAIN")),
        )


@dataclass(frozen=True)
class ClaimLineageNode:
    """One claim node in the edition's parent/dependent reference graph."""

    claim_number: int
    section_label: str
    char_start: int
    char_end: int
    is_independent: bool
    parent_claim_numbers: tuple[int, ...] = field(default_factory=tuple)
    root_claim_number: int | None = None
    lineage_depth: int = 0
    ancestor_claim_numbers: tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_number": self.claim_number,
            "section_label": self.section_label,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "is_independent": self.is_independent,
            "parent_claim_numbers": list(self.parent_claim_numbers),
            "root_claim_number": self.root_claim_number,
            "lineage_depth": self.lineage_depth,
            "ancestor_claim_numbers": list(self.ancestor_claim_numbers),
        }


@dataclass(frozen=True)
class ClaimLineageMap:
    """Deterministic claim dependency graph for one patent edition."""

    edition_id: str
    nodes: tuple[ClaimLineageNode, ...] = field(default_factory=tuple)

    def node(self, claim_number: int) -> ClaimLineageNode | None:
        for item in self.nodes:
            if item.claim_number == int(claim_number):
                return item
        return None

    @property
    def claim_numbers(self) -> tuple[int, ...]:
        return tuple(item.claim_number for item in self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "nodes": [item.to_dict() for item in self.nodes],
        }


@dataclass(frozen=True)
class ClauseChunk:
    """Structured patent clause chunk anchored to exact original character offsets."""

    chunk_id: str
    doc_id: str
    edition_id: str
    section_kind: str
    section_label: str
    chunk_index: int
    char_start: int
    char_end: int
    verbatim_text: str
    normalized_search_text: str
    ipc_class: str
    security_level: int
    department_code: str
    sentence_spans: tuple[SentenceSpan, ...] = field(default_factory=tuple)
    # TRAP-55: claim dependency lineage (only populated for CLAIM-section chunks).
    claim_number: int | None = None
    parent_claim_numbers: tuple[int, ...] = field(default_factory=tuple)
    root_claim_number: int | None = None
    claim_lineage_depth: int = 0
    lineage_anchors: tuple[ClaimLineageAnchor, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "edition_id": self.edition_id,
            "section_kind": self.section_kind,
            "section_label": self.section_label,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "verbatim_text": self.verbatim_text,
            "normalized_search_text": self.normalized_search_text,
            "ipc_class": self.ipc_class,
            "security_level": self.security_level,
            "department_code": self.department_code,
            "sentence_spans": [span.to_dict() for span in self.sentence_spans],
            "claim_number": self.claim_number,
            "parent_claim_numbers": list(self.parent_claim_numbers),
            "root_claim_number": self.root_claim_number,
            "claim_lineage_depth": self.claim_lineage_depth,
            "lineage_anchors": [anchor.to_dict() for anchor in self.lineage_anchors],
        }


@dataclass(frozen=True)
class OffsetVerificationResult:
    """Result of verifying all chunk and sentence offsets against the original text."""

    edition_id: str
    total_chunks: int
    verified_chunks: int
    verified_sentences: int
    mismatches: tuple[str, ...] = field(default_factory=tuple)

    @property
    def all_exact(self) -> bool:
        return len(self.mismatches) == 0 and self.verified_chunks == self.total_chunks

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "total_chunks": self.total_chunks,
            "verified_chunks": self.verified_chunks,
            "verified_sentences": self.verified_sentences,
            "all_exact": self.all_exact,
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class ChunkingReport:
    """Chunking output bundle with exact offset verification summary."""

    doc_id: str
    edition_id: str
    chunks: tuple[ClauseChunk, ...]
    verification: OffsetVerificationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "edition_id": self.edition_id,
            "chunk_count": len(self.chunks),
            "verification": self.verification.to_dict(),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
