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
