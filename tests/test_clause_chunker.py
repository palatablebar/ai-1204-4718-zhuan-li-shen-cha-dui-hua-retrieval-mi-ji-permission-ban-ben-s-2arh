"""Unit tests for M1 clause_chunker: structured patent chunking and exact offsets (TRAP-45)."""

from __future__ import annotations

import unittest
import unicodedata

from patent_rag_vault.clause_chunker import (
    ClauseChunk,
    ClauseChunkerService,
    ClauseDocumentInput,
)


class TestClauseChunker(unittest.TestCase):
    """Dedicated unit tests for patent claims and specification chunking."""

    def setUp(self) -> None:
        self.service = ClauseChunkerService(max_chunk_chars=160, overlap_sentences=1)
        self.complex_patent_text = (
            "【权利要求1】一种高镍正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂，其特征在于表面包覆厚度为３～８ｎｍ的"
            "LiNbO₃快离子导体层与α-Al₂O₃抗HF腐蚀层；在２５℃下４.３Ｖ循环５００次后容量保持率≥９２.４％。\n"
            "【权利要求2】根据权利要求1所述的正极材料，残余Li₂CO₃质量分数＜０.０８％；"
            "可抑制Fe³⁺/Ni⁴⁺催化副反应并降低界面阻抗（由１８５Ω·cm²降至３１Ω·cm²）。\n"
            "【具体实施例1】称取单晶LiNi₀.₈Co₀.₁Mn₀.₁O₂微球（D₅₀＝４.２μｍ），在５５０℃氧气氛中退火６小时。"
            "测试表明H₂SO₄浸出率下降８０％且循环稳定性良好。"
        )
        self.doc = ClauseDocumentInput(
            doc_id="PAT-TEST-01",
            edition_id="PAT-TEST-01-REV1",
            title="高镍三元正极材料双层包覆工艺",
            ipc_class="H01M4/525",
            department_code="DEPT-CHEM-MAT",
            security_level=0,
            raw_text=self.complex_patent_text,
        )

    def test_exact_codepoint_offsets_preserve_chemical_and_fullwidth_text(self) -> None:
        """TRAP-45: chunk and sentence [char_start, char_end) slices must reconstruct raw_text verbatim."""
        report = self.service.chunk_edition(self.doc)
        self.assertTrue(report.verification.all_exact)
        self.assertGreaterEqual(len(report.chunks), 3)
        for chunk in report.chunks:
            self.assertEqual(
                self.complex_patent_text[chunk.char_start : chunk.char_end],
                chunk.verbatim_text,
            )
            for span in chunk.sentence_spans:
                self.assertEqual(
                    self.complex_patent_text[span.char_start : span.char_end],
                    span.verbatim_text,
                )

    def test_anti_naive_nfkc_premature_normalization_causes_offset_drift(self) -> None:
        """TRAP-45 counterexample: NFKC-normalizing before slicing drifts length vs original text."""
        text_with_compat = "【权利要求1】催化剂含α-Al₂O₃（含量５.０％），耐温７２０℃与５００㎡/g比表面积。"
        nfkc_text = unicodedata.normalize("NFKC", text_with_compat)
        self.assertNotEqual(len(nfkc_text), len(text_with_compat))
        doc = ClauseDocumentInput(
            doc_id="PAT-NFKC-01",
            edition_id="PAT-NFKC-01-E1",
            title="NFKC Drift Counterexample",
            ipc_class="C01F7/02",
            department_code="DEPT-CHEM-MAT",
            security_level=0,
            raw_text=text_with_compat,
        )
        report = self.service.chunk_edition(doc)
        self.assertTrue(report.verification.all_exact)
        chunk = report.chunks[0]
        self.assertEqual(text_with_compat[chunk.char_start : chunk.char_end], chunk.verbatim_text)
        self.assertIn("al2o3", chunk.normalized_search_text)
        self.assertIn("5.0%", chunk.normalized_search_text)

    def test_structural_section_classification_and_english_claims(self) -> None:
        """Verify mixed Chinese/English claims and numbered paragraph classification."""
        bilingual_text = (
            "Claim 1. A solid-state electrolyte Li₅.₈PS₄.₈Cl₁.₂O₀.₂ exhibiting conductivity 6.8 mS/cm.\n"
            "[0001] The electrolyte suppresses H₂S evolution under 15% relative humidity.\n"
            "【背景技术】常规硫化物电解质易与空气中水分反应。"
        )
        doc = ClauseDocumentInput(
            doc_id="PAT-BI-02",
            edition_id="PAT-BI-02-E1",
            title="Bilingual Solid Electrolyte",
            ipc_class="H01M10/0562",
            department_code="DEPT-CHEM-MAT",
            security_level=1,
            raw_text=bilingual_text,
        )
        report = self.service.chunk_edition(doc)
        kinds = [chunk.section_kind for chunk in report.chunks]
        self.assertEqual(kinds, ["CLAIM", "PARAGRAPH", "BACKGROUND"])
        self.assertTrue(report.verification.all_exact)

    def test_overlap_splitting_on_long_clause_keeps_exact_bounds(self) -> None:
        """Long clauses split across multiple overlapping chunks still slice raw_text exactly."""
        short_chunker = ClauseChunkerService(max_chunk_chars=80, overlap_sentences=1)
        report = short_chunker.chunk_edition(self.doc)
        self.assertGreater(len(report.chunks), 4)
        for chunk in report.chunks:
            self.assertEqual(
                self.complex_patent_text[chunk.char_start : chunk.char_end],
                chunk.verbatim_text,
            )

    def test_audit_offsets_detects_tampered_chunk_slice(self) -> None:
        """audit_offsets must flag any chunk whose char_start/char_end drifted from verbatim_text."""
        report = self.service.chunk_edition(self.doc)
        good = report.chunks[0]
        drifted = ClauseChunk(
            chunk_id=good.chunk_id,
            doc_id=good.doc_id,
            edition_id=good.edition_id,
            section_kind=good.section_kind,
            section_label=good.section_label,
            chunk_index=good.chunk_index,
            char_start=good.char_start + 1,
            char_end=good.char_end,
            verbatim_text=good.verbatim_text,
            normalized_search_text=good.normalized_search_text,
            ipc_class=good.ipc_class,
            security_level=good.security_level,
            department_code=good.department_code,
            sentence_spans=good.sentence_spans,
        )
        audit = self.service.audit_offsets(self.doc.edition_id, self.complex_patent_text, [drifted])
        self.assertFalse(audit.all_exact)
        self.assertGreaterEqual(len(audit.mismatches), 1)

    def test_empty_document_returns_zero_chunks_cleanly(self) -> None:
        """Whitespace-only patent text yields zero chunks without raising exceptions."""
        blank_doc = ClauseDocumentInput(
            doc_id="PAT-BLANK",
            edition_id="PAT-BLANK-E1",
            title="Empty",
            ipc_class="H01M",
            department_code="DEPT-CHEM-MAT",
            security_level=0,
            raw_text="   \n\t  ",
        )
        report = self.service.chunk_edition(blank_doc)
        self.assertEqual(len(report.chunks), 0)
        self.assertTrue(report.verification.all_exact)


if __name__ == "__main__":
    unittest.main()
