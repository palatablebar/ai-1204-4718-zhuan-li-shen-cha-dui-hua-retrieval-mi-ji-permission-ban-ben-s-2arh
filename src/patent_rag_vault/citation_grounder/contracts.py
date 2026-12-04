"""Public contracts for temperature-scaled confidence calibration and offset citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalibrationPair:
    """Validation logit-label observation used to fit temperature scaling (TRAP-44)."""

    raw_logit: float
    label: int


@dataclass(frozen=True)
class GroundingPolicy:
    """Thresholds controlling confidence calibration and OOD/ungrounded refusal."""

    temperature: float = 2.15
    ece_bins: int = 10
    refusal_confidence_threshold: float = 0.52
    min_term_coverage: float = 0.22
    max_citations: int = 3
    # TRAP-55: evidence context window (replaces the hard hits[:3] truncation) and
    # lineage-aware parent/root citation companions that survive tight citation quotas.
    evidence_context_chunks: int = 6
    include_lineage_ancestor_citations: bool = True
    max_lineage_companions: int = 4


@dataclass(frozen=True)
class TemperatureCalibrationReport:
    """Calibration diagnostics comparing raw vs. temperature-scaled ECE and NLL."""

    fitted_temperature: float
    raw_ece: float
    calibrated_ece: float
    raw_nll: float
    calibrated_nll: float
    sample_count: int
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitted_temperature": round(self.fitted_temperature, 6),
            "raw_ece": round(self.raw_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "raw_nll": round(self.raw_nll, 6),
            "calibrated_nll": round(self.calibrated_nll, 6),
            "sample_count": self.sample_count,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class GroundedCitation:
    """Single sentence-level citation verified against authoritative edition raw_text."""

    citation_tag: str
    doc_id: str
    edition_id: str
    chunk_id: str
    char_start: int
    char_end: int
    excerpt: str
    offset_verified: bool
    support_score: float
    # TRAP-55: 主从权项溯源 metadata (PRIMARY = ranked hit; the rest are lineage anchors).
    claim_number: int | None = None
    parent_claim_numbers: tuple[int, ...] = field(default_factory=tuple)
    root_claim_number: int | None = None
    lineage_role: str = "PRIMARY"
    companion_of_chunk_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_tag": self.citation_tag,
            "doc_id": self.doc_id,
            "edition_id": self.edition_id,
            "chunk_id": self.chunk_id,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "excerpt": self.excerpt,
            "offset_verified": self.offset_verified,
            "support_score": round(self.support_score, 6),
            "claim_number": self.claim_number,
            "parent_claim_numbers": list(self.parent_claim_numbers),
            "root_claim_number": self.root_claim_number,
            "lineage_role": self.lineage_role,
            "companion_of_chunk_id": self.companion_of_chunk_id,
        }


@dataclass(frozen=True)
class GroundedAnswer:
    """Grounded examination response or explicit refusal with calibrated confidence."""

    answer_status: str
    answer_text: str
    raw_confidence: float
    calibrated_confidence: float
    temperature_used: float
    term_coverage: float
    citations: tuple[GroundedCitation, ...] = field(default_factory=tuple)
    refusal_reason: str = ""
    all_offsets_verified: bool = True
    # TRAP-55: deterministic parent->child provenance chains attached to primary citations.
    lineage_links: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_status": self.answer_status,
            "answer_text": self.answer_text,
            "raw_confidence": round(self.raw_confidence, 6),
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "temperature_used": round(self.temperature_used, 6),
            "term_coverage": round(self.term_coverage, 6),
            "all_offsets_verified": self.all_offsets_verified,
            "refusal_reason": self.refusal_reason,
            "citations": [cit.to_dict() for cit in self.citations],
            "lineage_links": list(self.lineage_links),
        }
