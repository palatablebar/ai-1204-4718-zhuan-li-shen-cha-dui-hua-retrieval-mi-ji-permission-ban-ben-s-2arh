"""Unit tests for M6 citation_grounder: temperature scaling ECE reduction, offset grounding, OOD refusal (TRAP-44, TRAP-45)."""

from __future__ import annotations

import unittest

from patent_rag_vault.citation_grounder import (
    CalibrationPair,
    CitationGrounderService,
    GroundingPolicy,
)
from patent_rag_vault.hybrid_locator.contracts import (
    HybridSearchResult,
    RetrievedChunkHit,
)


class TestCitationGrounder(unittest.TestCase):
    """Dedicated unit tests for confidence calibration, exact offset verification, and OOD refusal."""

    def setUp(self) -> None:
        self.service = CitationGrounderService(
            policy=GroundingPolicy(
                temperature=2.0,
                ece_bins=10,
                refusal_confidence_threshold=0.52,
                min_term_coverage=0.22,
            )
        )
        self.raw_text = (
            "【权利要求1】一种高镍三元正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂，内层为厚度３～８ｎｍ的"
            "LiNbO₃快离子导体层，外层为α-Al₂O₃保护层，残余Li₂CO₃质量分数低于０.０８％。"
        )

    def test_temperature_scaling_reduces_ece_and_nll_on_overconfident_logits(self) -> None:
        """TRAP-44: fitted temperature T > 1 strictly lowers ECE and NLL vs uncalibrated raw probabilities."""
        pairs = [
            CalibrationPair(raw_logit=4.2, label=1),
            CalibrationPair(raw_logit=3.5, label=1),
            CalibrationPair(raw_logit=2.9, label=0),
            CalibrationPair(raw_logit=2.4, label=1),
            CalibrationPair(raw_logit=1.8, label=0),
            CalibrationPair(raw_logit=1.2, label=1),
            CalibrationPair(raw_logit=0.6, label=0),
            CalibrationPair(raw_logit=-0.4, label=0),
            CalibrationPair(raw_logit=-1.5, label=0),
            CalibrationPair(raw_logit=-2.8, label=0),
        ]
        report = self.service.calibrate_temperature(pairs, apply_fitted=True)
        self.assertEqual(report.status_code, "CALIBRATED")
        self.assertGreater(report.fitted_temperature, 1.0)
        self.assertLess(report.calibrated_nll, report.raw_nll)
        self.assertLess(report.calibrated_ece, report.raw_ece)

    def test_grounded_answer_verifies_exact_character_offsets(self) -> None:
        """TRAP-45: grounded citations verify edition_raw_text[char_start:char_end] == excerpt."""
        hit = RetrievedChunkHit(
            rank=1,
            chunk_id="ED-1::C000",
            doc_id="PAT-1",
            edition_id="ED-1",
            section_kind="CLAIM",
            section_label="权利要求1",
            char_start=0,
            char_end=len(self.raw_text),
            verbatim_text=self.raw_text,
            ipc_class="H01M4/525",
            security_level=0,
            bm25_score=4.2,
            vector_score=0.78,
            rrf_score=0.016,
            quantile_score=1.0,
            fused_score=0.26,
            matched_terms=("正极", "材料", "linbo3", "li2co3"),
        )
        search_res = HybridSearchResult(
            examiner_id="EXM-CHEM-01",
            query_text="LiNi₀.₈Co₀.₁Mn₀.₁O₂正极材料LiNbO₃包覆与残余Li₂CO₃质量分数",
            status_code="OK",
            cache_status="MISS",
            acl_epoch=1,
            version_epoch=1,
            permitted_doc_count=1,
            active_edition_count=1,
            candidate_chunk_count=1,
            hits=(hit,),
        )
        answer = self.service.ground_search_result(search_res, {"ED-1": self.raw_text})
        self.assertEqual(answer.answer_status, "GROUNDED_ANSWER")
        self.assertTrue(answer.all_offsets_verified)
        self.assertEqual(len(answer.citations), 1)
        ok, failures = self.service.verify_citations(answer.citations, {"ED-1": self.raw_text})
        self.assertTrue(ok)
        self.assertEqual(failures, [])

    def test_ood_or_low_coverage_question_triggers_explicit_refusal(self) -> None:
        """TRAP-44: out-of-distribution question with weak overlap is explicitly refused."""
        weak_hit = RetrievedChunkHit(
            rank=1,
            chunk_id="ED-1::C000",
            doc_id="PAT-1",
            edition_id="ED-1",
            section_kind="CLAIM",
            section_label="权利要求1",
            char_start=0,
            char_end=len(self.raw_text),
            verbatim_text=self.raw_text,
            ipc_class="H01M4/525",
            security_level=0,
            bm25_score=0.15,
            vector_score=0.04,
            rrf_score=0.016,
            quantile_score=1.0,
            fused_score=0.26,
            matched_terms=("材料",),
        )
        search_res = HybridSearchResult(
            examiner_id="EXM-CHEM-01",
            query_text="比特币永续合约跨交易所高频套利策略及法式可颂烘焙工艺材料",
            status_code="OK",
            cache_status="MISS",
            acl_epoch=1,
            version_epoch=1,
            permitted_doc_count=1,
            active_edition_count=1,
            candidate_chunk_count=1,
            hits=(weak_hit,),
        )
        answer = self.service.ground_search_result(search_res, {"ED-1": self.raw_text})
        self.assertEqual(answer.answer_status, "REFUSED_UNGROUNDED")
        self.assertEqual(answer.citations, ())
        self.assertIn("拒答", answer.answer_text)

    def test_empty_hits_returns_explicit_no_evidence_refusal(self) -> None:
        """Empty retrieval result must yield REFUSED_NO_ACCESSIBLE_EVIDENCE without crashing."""
        empty_res = HybridSearchResult(
            examiner_id="EXM-REVOKED-04",
            query_text="硅光激光雷达",
            status_code="EXAMINER_REVOKED",
            cache_status="BYPASSED_UNAUTHORIZED",
            acl_epoch=1,
            version_epoch=1,
            permitted_doc_count=0,
            active_edition_count=0,
            candidate_chunk_count=0,
            hits=(),
        )
        answer = self.service.ground_search_result(empty_res, {})
        self.assertEqual(answer.answer_status, "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertIn("EXAMINER_REVOKED", answer.refusal_reason)

    def test_drifted_offset_rejected_during_citation_grounding(self) -> None:
        """TRAP-45: if a hit's verbatim_text does not match raw_text[start:end], refuse instead of hallucinating."""
        bad_hit = RetrievedChunkHit(
            rank=1,
            chunk_id="ED-1::C000",
            doc_id="PAT-1",
            edition_id="ED-1",
            section_kind="CLAIM",
            section_label="权利要求1",
            char_start=2,
            char_end=len(self.raw_text),
            verbatim_text=self.raw_text,
            ipc_class="H01M4/525",
            security_level=0,
            bm25_score=5.0,
            vector_score=0.90,
            rrf_score=0.016,
            quantile_score=1.0,
            fused_score=0.26,
            matched_terms=("正极", "材料", "linbo3", "li2co3"),
        )
        search_res = HybridSearchResult(
            examiner_id="EXM-CHEM-01",
            query_text="LiNi₀.₈Co₀.₁Mn₀.₁O₂正极材料LiNbO₃包覆与残余Li₂CO₃质量分数",
            status_code="OK",
            cache_status="MISS",
            acl_epoch=1,
            version_epoch=1,
            permitted_doc_count=1,
            active_edition_count=1,
            candidate_chunk_count=1,
            hits=(bad_hit,),
        )
        answer = self.service.ground_search_result(search_res, {"ED-1": self.raw_text})
        self.assertEqual(answer.answer_status, "REFUSED_OFFSET_MISMATCH")
        self.assertFalse(answer.all_offsets_verified)
        self.assertEqual(answer.citations, ())

    def test_empty_ece_and_empty_calibration_set_safe(self) -> None:
        """Empty calibration inputs return 0.0 ECE and EMPTY_CALIBRATION_SET safely."""
        self.assertEqual(self.service.measure_ece([], []), 0.0)
        report = self.service.calibrate_temperature([], apply_fitted=False)
        self.assertEqual(report.status_code, "EMPTY_CALIBRATION_SET")
        self.assertEqual(report.fitted_temperature, 1.0)


if __name__ == "__main__":
    unittest.main()
