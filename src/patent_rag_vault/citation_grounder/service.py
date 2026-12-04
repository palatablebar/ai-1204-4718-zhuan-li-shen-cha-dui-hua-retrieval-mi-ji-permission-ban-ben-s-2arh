"""Public service facade for confidence calibration, offset verification, and grounding."""

from __future__ import annotations

from typing import Mapping, Sequence

from patent_rag_vault.citation_grounder.calibrator import (
    compute_ece,
    fit_temperature_scaling,
    stable_sigmoid,
    synthesize_grounded_answer,
    verify_citation_offset,
)
from patent_rag_vault.citation_grounder.contracts import (
    CalibrationPair,
    GroundedAnswer,
    GroundedCitation,
    GroundingPolicy,
    TemperatureCalibrationReport,
)
from patent_rag_vault.hybrid_locator.contracts import HybridSearchResult


class CitationGrounderService:
    """Calibrates evidence support probabilities and enforces exact offset grounding."""

    def __init__(self, policy: GroundingPolicy | None = None) -> None:
        self.policy = policy or GroundingPolicy()

    def calibrate_temperature(
        self,
        pairs: Sequence[CalibrationPair],
        apply_fitted: bool = True,
    ) -> TemperatureCalibrationReport:
        """Fit temperature scaling on validation pairs and optionally update policy."""
        report = fit_temperature_scaling(pairs, num_bins=self.policy.ece_bins)
        if apply_fitted and report.status_code == "CALIBRATED":
            self.policy = GroundingPolicy(
                temperature=report.fitted_temperature,
                ece_bins=self.policy.ece_bins,
                refusal_confidence_threshold=self.policy.refusal_confidence_threshold,
                min_term_coverage=self.policy.min_term_coverage,
                max_citations=self.policy.max_citations,
            )
        return report

    def calibrate_probability(self, raw_logit: float) -> float:
        """Apply current temperature scaling to a raw evidence support logit."""
        return stable_sigmoid(float(raw_logit) / max(0.1, float(self.policy.temperature)))

    def measure_ece(
        self,
        probabilities: Sequence[float],
        labels: Sequence[int],
    ) -> float:
        """Compute empty-bin safe ECE under configured bin count."""
        return compute_ece(probabilities, labels, num_bins=self.policy.ece_bins)

    def ground_search_result(
        self,
        search_result: HybridSearchResult,
        edition_raw_texts: Mapping[str, str],
    ) -> GroundedAnswer:
        """Produce a grounded response with verified exact offsets or explicit OOD refusal."""
        return synthesize_grounded_answer(
            query_text=search_result.query_text,
            retrieval_status=search_result.status_code,
            hits=search_result.hits,
            edition_raw_texts=edition_raw_texts,
            policy=self.policy,
        )

    def verify_citations(
        self,
        citations: Sequence[GroundedCitation],
        edition_raw_texts: Mapping[str, str],
    ) -> tuple[bool, list[str]]:
        """Re-verify every citation span directly against authoritative edition raw texts."""
        failures: list[str] = []
        for cit in citations:
            if not verify_citation_offset(cit, edition_raw_texts):
                failures.append(cit.citation_tag)
        return len(failures) == 0, failures
