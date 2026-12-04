"""Evidence temperature-scaling calibration, offset grounding, and OOD refusal module."""

from __future__ import annotations

from patent_rag_vault.citation_grounder.contracts import (
    CalibrationPair,
    GroundedAnswer,
    GroundedCitation,
    GroundingPolicy,
    TemperatureCalibrationReport,
)
from patent_rag_vault.citation_grounder.service import CitationGrounderService

__all__ = [
    "CalibrationPair",
    "CitationGrounderService",
    "GroundedAnswer",
    "GroundedCitation",
    "GroundingPolicy",
    "TemperatureCalibrationReport",
]
