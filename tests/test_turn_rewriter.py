"""Unit tests for M2 turn_rewriter: multi-turn coreference and batch invariance (TRAP-53)."""

from __future__ import annotations

import unittest

from patent_rag_vault.turn_rewriter import (
    DialogueTurn,
    RewriteRequest,
    TurnRewriterService,
)


class TestTurnRewriter(unittest.TestCase):
    """Dedicated unit tests for examiner dialogue coreference resolution and batch invariance."""

    def setUp(self) -> None:
        self.service = TurnRewriterService(max_history_turns=6, enable_ipc_expansion=True)

    def test_resolves_material_anaphora_and_carries_patent_anchor(self) -> None:
        """Demonstratives referencing a prior chemical material resolve deterministically."""
        req = RewriteRequest(
            session_id="S-01",
            examiner_id="EXM-CHEM-01",
            history=(
                DialogueTurn(
                    role="examiner",
                    text="核查专利CN202410088123.4中LiNi₀.₈Co₀.₁Mn₀.₁O₂正极材料的双层包覆方案。",
                ),
            ),
            current_query="该正极材料的残余Li₂CO₃质量分数是多少？",
        )
        result = self.service.rewrite_single(req)
        self.assertTrue(result.coreference_applied)
        self.assertIn("LiNi₀.₈Co₀.₁Mn₀.₁O₂", result.rewritten_query)
        self.assertIn("CN202410088123.4", result.rewritten_query)
        self.assertIn("H01M", result.inferred_ipc_hints)

    def test_resolves_device_and_claim_references(self) -> None:
        """Device and claim coreference terms resolve to most recent dialogue turn."""
        req = RewriteRequest(
            session_id="S-02",
            examiner_id="EXM-SEMI-02",
            history=(
                DialogueTurn(
                    role="examiner",
                    text="先看硅光FMCW激光雷达相干接收芯片的权利要求1。",
                ),
                DialogueTurn(
                    role="assistant",
                    text="权利要求2进一步限定了MZI延时臂光程差。",
                ),
            ),
            current_query="该激光雷达芯片在250m下的测距精度以及上述权利要求的光程差参数？",
        )
        result = self.service.rewrite_single(req)
        self.assertTrue(result.coreference_applied)
        self.assertIn("硅光FMCW激光雷达相干接收芯片", result.rewritten_query)
        self.assertIn("权利要求2", result.rewritten_query)
        self.assertIn("G01S", result.inferred_ipc_hints)

    def test_single_vs_batch_rewrite_strict_batch_invariance(self) -> None:
        """TRAP-53: single rewrite_single and batched rewrite_batch must match bit-for-bit."""
        requests = [
            RewriteRequest(
                session_id="S-B1",
                examiner_id="EXM-CHEM-01",
                history=(DialogueTurn("examiner", "分析硫化物固态电解质Li₅.₈PS₄.₈Cl₁.₂O₀.₂电导率。"),),
                current_query="上述电解质的H₂S释放量指标是多少？",
            ),
            RewriteRequest(
                session_id="S-B2",
                examiner_id="EXM-SEMI-02",
                history=(DialogueTurn("examiner", "查看低温Cu-Cu/SiO₂混合键合三维堆叠结构。"),),
                current_query="所述结构的键合退火温度上限是多少？",
            ),
            RewriteRequest(
                session_id="S-B3",
                examiner_id="EXM-CHEM-01",
                history=(),
                current_query="独立查询：高镍正极材料烧结温度范围",
            ),
        ]
        self.assertTrue(self.service.verify_batch_invariance(requests))
        batched = self.service.rewrite_batch(requests)
        reversed_batched = self.service.rewrite_batch(list(reversed(requests)))
        self.assertEqual(batched.items[0], reversed_batched.items[-1])
        self.assertEqual(batched.items[1], reversed_batched.items[1])
        self.assertEqual(batched.items[2], reversed_batched.items[0])

    def test_no_history_keeps_query_unchanged_and_no_coref_flag(self) -> None:
        """Queries without dialogue history should not hallucinate antecedents."""
        req = RewriteRequest(
            session_id="S-04",
            examiner_id="EXM-CHEM-01",
            history=(),
            current_query="该正极材料的包覆厚度是多少？",
        )
        result = self.service.rewrite_single(req)
        self.assertFalse(result.coreference_applied)
        self.assertEqual(result.rewritten_query, req.current_query)
        self.assertEqual(len(result.resolved_bindings), 0)

    def test_history_window_truncation_ignores_expired_turns(self) -> None:
        """Only the last max_history_turns turns participate in antecedent binding."""
        short_rewriter = TurnRewriterService(max_history_turns=1)
        req = RewriteRequest(
            session_id="S-05",
            examiner_id="EXM-CHEM-01",
            history=(
                DialogueTurn("examiner", "早期讨论CN202010000001.1的LiFePO₄材料。"),
                DialogueTurn("examiner", "当前聚焦LiNi₀.₈Co₀.₁Mn₀.₁O₂正极材料。"),
            ),
            current_query="该材料的循环保持率如何？",
        )
        result = short_rewriter.rewrite_single(req)
        self.assertIn("LiNi₀.₈Co₀.₁Mn₀.₁O₂", result.rewritten_query)
        self.assertNotIn("CN202010000001.1", result.rewritten_query)

    def test_validation_rejects_empty_examiner_id(self) -> None:
        """Empty examiner_id must raise ValueError cleanly."""
        bad_req = RewriteRequest(session_id="S-06", examiner_id="   ", current_query="测试")
        with self.assertRaises(ValueError):
            self.service.rewrite_single(bad_req)


if __name__ == "__main__":
    unittest.main()
