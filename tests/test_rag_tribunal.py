"""Unit tests for M7 rag_tribunal: full-pipeline receipts, docket audit, and propagation."""

from __future__ import annotations

import unittest
from pathlib import Path

from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.rag_tribunal import (
    RagTribunalService,
    TribunalQueryRequest,
)
from patent_rag_vault.turn_rewriter import DialogueTurn

BASELINE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "patent_corpus_baseline.json"
POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "vault_policy.json"


class TestRagTribunal(unittest.TestCase):
    """Dedicated unit tests for the full-pipeline RAG tribunal and compliance docket."""

    def setUp(self) -> None:
        self.db = VaultDB(":memory:")
        self.db.seed_from_baseline_file(BASELINE_PATH)
        self.tribunal = RagTribunalService.from_vault_and_policy(
            vault_db=self.db,
            policy_path=POLICY_PATH,
        )

    def tearDown(self) -> None:
        self.db.close()

    def test_empty_docket_audit_returns_zero_safe_summary(self) -> None:
        """TRAP-43: auditing an empty tribunal docket returns EMPTY_DOCKET with zero division safety."""
        summary = self.tribunal.audit_docket()
        self.assertEqual(summary.status_code, "EMPTY_DOCKET")
        self.assertEqual(summary.total_receipts, 0)
        self.assertEqual(summary.refusal_rate, 0.0)
        self.assertEqual(summary.offset_verification_rate, 0.0)

    def test_multi_turn_examination_persists_grounded_receipt_with_offsets(self) -> None:
        """Multi-turn query resolves anaphora, grounds exact offsets, and persists docket receipt."""
        req = TribunalQueryRequest(
            session_id="TRIB-S1",
            examiner_id="EXM-CHEM-01",
            as_of="2025-08-15T12:00:00Z",
            history=(
                DialogueTurn(
                    role="examiner",
                    text="核查CN202410088123.4高镍三元正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂双层包覆方案。",
                ),
            ),
            current_query="该正极材料的残余Li₂CO₃质量分数和界面阻抗降幅是多少？",
            turn_index=1,
        )
        receipt = self.tribunal.examine_turn(req)
        self.assertTrue(receipt.coreference_applied)
        self.assertEqual(receipt.answer_status, "GROUNDED_ANSWER")
        self.assertTrue(receipt.all_offsets_verified)
        self.assertGreaterEqual(len(receipt.citations), 1)
        self.assertTrue(
            all(cit["edition_id"] == "PAT-CN2024100881-REV2" for cit in receipt.citations[:1])
        )
        persisted = self.db.list_tribunal_receipts(session_id="TRIB-S1")
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0]["receipt_id"], receipt.receipt_id)

    def test_superseded_edition_is_blocked_and_never_cited(self) -> None:
        """Superseded PUB1 edition must be recorded in blocked_editions and never cited."""
        req = TribunalQueryRequest(
            session_id="TRIB-S2",
            examiner_id="EXM-CHEM-01",
            as_of="2025-08-15T12:00:00Z",
            current_query="高镍正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂双层梯度包覆与α-Al₂O₃",
        )
        receipt = self.tribunal.examine_turn(req)
        blocked_ids = {item["edition_id"] for item in receipt.blocked_editions}
        cited_ids = {cit["edition_id"] for cit in receipt.citations}
        self.assertIn("PAT-CN2024100881-PUB1", blocked_ids)
        self.assertNotIn("PAT-CN2024100881-PUB1", cited_ids)

    def test_tribunal_batch_invariance_matches_single_execution(self) -> None:
        """TRAP-53: full-pipeline examine_batch matches examine_turn across multiple examiners."""
        reqs = [
            TribunalQueryRequest(
                session_id="TRIB-B1",
                examiner_id="EXM-CHEM-01",
                as_of="2025-08-15T12:00:00Z",
                history=(DialogueTurn("examiner", "分析LiNi₀.₈Co₀.₁Mn₀.₁O₂正极材料包覆结构。"),),
                current_query="该材料的残余Li₂CO₃质量分数是多少？",
                turn_index=1,
            ),
            TribunalQueryRequest(
                session_id="TRIB-B2",
                examiner_id="EXM-SEMI-02",
                as_of="2025-08-15T12:00:00Z",
                history=(DialogueTurn("examiner", "查阅硅光FMCW激光雷达相干接收芯片。"),),
                current_query="该激光雷达芯片的MZI延时臂光程差是多少？",
                turn_index=1,
            ),
        ]
        self.assertTrue(self.tribunal.verify_end_to_end_batch_invariance(reqs))

    def test_edition_invalidation_propagation_updates_epochs_and_refuses_removed_evidence(self) -> None:
        """TRAP-54: invalidating an edition propagates via SQLite so subsequent queries refuse stale facts."""
        req = TribunalQueryRequest(
            session_id="TRIB-INV",
            examiner_id="EXM-CHEM-01",
            as_of="2025-08-15T12:00:00Z",
            current_query="耐湿性硫化物固态电解质Li₅.₈PS₄.₈Cl₁.₂O₀.₂在干燥间暴露后的H₂S释放量与球磨烧结参数",
        )
        before = self.tribunal.examine_turn(req)
        self.assertEqual(before.answer_status, "GROUNDED_ANSWER")
        self.assertTrue(any(c["edition_id"] == "PAT-CN2024101542-REV1" for c in before.citations))

        prop = self.tribunal.invalidate_edition_and_propagate(
            edition_id="PAT-CN2024101542-REV1",
            expected_lock_version=1,
            reason="withdrawn_by_applicant",
            target_status="WITHDRAWN",
        )
        self.assertEqual(prop.version_epoch, 2)
        self.assertGreaterEqual(prop.purged_cache_entries, 1)

        after = self.tribunal.examine_turn(req)
        self.assertFalse(any(c["edition_id"] == "PAT-CN2024101542-REV1" for c in after.citations))
        self.assertIn("PAT-CN2024101542-REV1", {b["edition_id"] for b in after.blocked_editions})

    def test_docket_audit_tracks_grounded_refused_and_acl_denials(self) -> None:
        """Docket audit summary accurately aggregates grounded answers, refusals, and ACL denials."""
        self.tribunal.examine_turn(
            TribunalQueryRequest(
                session_id="AUD-1",
                examiner_id="EXM-CHEM-01",
                as_of="2025-08-15T12:00:00Z",
                current_query="高镍正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂双层包覆残余Li₂CO₃",
            )
        )
        self.tribunal.examine_turn(
            TribunalQueryRequest(
                session_id="AUD-2",
                examiner_id="EXM-REVOKED-04",
                as_of="2025-08-15T12:00:00Z",
                current_query="硅光FMCW激光雷达芯片参数",
            )
        )
        summary = self.tribunal.audit_docket()
        self.assertEqual(summary.status_code, "OK")
        self.assertEqual(summary.total_receipts, 2)
        self.assertEqual(summary.grounded_count, 1)
        self.assertEqual(summary.refused_count, 1)
        self.assertAlmostEqual(summary.refusal_rate, 0.5, places=5)
        self.assertGreater(summary.total_acl_denials, 0)
        self.assertEqual(summary.offset_verification_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
