"""Unit tests for M4 hybrid_locator: RRF scale invariance, empty metrics, batch invariance, stale cache (TRAP-43, TRAP-50, TRAP-53, TRAP-54)."""

from __future__ import annotations

import unittest
from pathlib import Path

from patent_rag_vault.acl_pre_filter import AclPreFilterService
from patent_rag_vault.clause_chunker import ClauseChunkerService
from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.hybrid_locator import (
    HybridLocatorService,
    HybridSearchConfig,
    HybridSearchRequest,
)
from patent_rag_vault.hybrid_locator.ranker import (
    compute_retrieval_metrics,
    naive_linear_fusion_order,
)
from patent_rag_vault.version_invalidator import VersionInvalidatorService

BASELINE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "patent_corpus_baseline.json"


class TestHybridLocator(unittest.TestCase):
    """Dedicated unit tests for dual-path hybrid search and fusion invariants."""

    def setUp(self) -> None:
        self.db = VaultDB(":memory:")
        self.db.seed_from_baseline_file(BASELINE_PATH)
        self.acl = AclPreFilterService(self.db)
        self.versions = VersionInvalidatorService(self.db)
        self.chunker = ClauseChunkerService(max_chunk_chars=260, overlap_sentences=1)
        self.locator = HybridLocatorService(
            vault_db=self.db,
            acl_service=self.acl,
            version_service=self.versions,
            chunker_service=self.chunker,
        )

    def tearDown(self) -> None:
        self.db.close()

    def test_scale_invariant_rrf_quantile_fusion_resists_heterogeneous_rescaling(self) -> None:
        """TRAP-50: multiplying BM25 by 1000x or vector cosine by 0.001x must NOT alter ranking or fused scores."""
        req = HybridSearchRequest(
            examiner_id="EXM-CHEM-01",
            query_text="LiNi₀.₈Co₀.₁Mn₀.₁O₂ 固态电解质 Li₆PS₅Cl 界面阻抗",
            query_digest="Q-SCALE-1",
            as_of="2025-08-15T12:00:00Z",
            ipc_hints=("H01M",),
            use_cache=False,
        )
        base_res = self.locator.locate_single(req, config_override=HybridSearchConfig())
        scaled_res = self.locator.locate_single(
            req,
            config_override=HybridSearchConfig(
                lexical_scale_multiplier=1000.0,
                vector_scale_multiplier=0.001,
            ),
        )
        self.assertEqual(base_res.status_code, "OK")
        self.assertGreaterEqual(len(base_res.hits), 2)
        self.assertEqual(
            [h.chunk_id for h in base_res.hits],
            [h.chunk_id for h in scaled_res.hits],
        )
        for h_base, h_scaled in zip(base_res.hits, scaled_res.hits):
            self.assertAlmostEqual(h_base.fused_score, h_scaled.fused_score, places=10)
            self.assertAlmostEqual(h_base.rrf_score, h_scaled.rrf_score, places=10)
            self.assertAlmostEqual(h_base.quantile_score, h_scaled.quantile_score, places=10)

        # Anti-naive counterexample: naive linear addition flips order when BM25 is scaled by 100x
        bm25_raw = {"C1": 0.40, "C2": 0.45}
        vec_raw = {"C1": 0.95, "C2": 0.10}
        naive_unscaled = naive_linear_fusion_order(bm25_raw, vec_raw)
        naive_scaled = naive_linear_fusion_order(
            {k: v * 100.0 for k, v in bm25_raw.items()},
            vec_raw,
        )
        self.assertEqual(naive_unscaled, ["C1", "C2"])
        self.assertEqual(naive_scaled, ["C2", "C1"])

    def test_empty_results_and_zero_denominator_metrics_safe(self) -> None:
        """TRAP-43: unauthorized examiner, no matching terms, and empty metric inputs never divide by zero."""
        revoked_req = HybridSearchRequest(
            examiner_id="EXM-REVOKED-04",
            query_text="硅光激光雷达",
            query_digest="Q-EMPTY-1",
            as_of="2025-08-15T12:00:00Z",
        )
        revoked_res = self.locator.locate_single(revoked_req)
        self.assertEqual(revoked_res.status_code, "EXAMINER_REVOKED")
        self.assertEqual(revoked_res.hits, ())

        unmatched_req = HybridSearchRequest(
            examiner_id="EXM-CHEM-01",
            query_text="比特币期货高频套利策略",
            query_digest="Q-EMPTY-2",
            as_of="2025-08-15T12:00:00Z",
        )
        unmatched_res = self.locator.locate_single(unmatched_req)
        self.assertEqual(unmatched_res.status_code, "NO_MATCHING_CHUNKS")
        self.assertEqual(unmatched_res.hits, ())

        m_empty_both = compute_retrieval_metrics([], [], k=5)
        self.assertEqual(m_empty_both.status_code, "EMPTY_BOTH")
        self.assertEqual(m_empty_both.precision_at_k, 0.0)
        self.assertEqual(m_empty_both.ndcg_at_k, 0.0)

        m_empty_ret = compute_retrieval_metrics([], ["PAT-CN2024100881"], k=5)
        self.assertEqual(m_empty_ret.status_code, "EMPTY_RETRIEVAL")
        self.assertEqual(m_empty_ret.recall_at_k, 0.0)

        m_zero_k = compute_retrieval_metrics(["PAT-CN2024100881"], ["PAT-CN2024100881"], k=0)
        self.assertEqual(m_zero_k.status_code, "INVALID_K")

    def test_single_and_batch_retrieval_strict_batch_invariance(self) -> None:
        """TRAP-53: locate_single and locate_batch return identical hits, ranks, and scores."""
        reqs = [
            HybridSearchRequest(
                examiner_id="EXM-CHEM-01",
                query_text="LiNi₀.₈Co₀.₁Mn₀.₁O₂ LiNbO₃ 残余Li₂CO₃",
                query_digest="Q-BI-1",
                as_of="2025-08-15T12:00:00Z",
                ipc_hints=("H01M",),
                use_cache=False,
            ),
            HybridSearchRequest(
                examiner_id="EXM-CHEM-01",
                query_text="硫化物固态电解质 H₂S释放量 球磨烧结",
                query_digest="Q-BI-2",
                as_of="2025-08-15T12:00:00Z",
                ipc_hints=("H01M",),
                use_cache=False,
            ),
            HybridSearchRequest(
                examiner_id="EXM-SEMI-02",
                query_text="FMCW 激光雷达 MZI 光程差 测距精度",
                query_digest="Q-BI-3",
                as_of="2025-08-15T12:00:00Z",
                ipc_hints=("G01S",),
                use_cache=False,
            ),
        ]
        singles = tuple(self.locator.locate_single(req) for req in reqs)
        batched = self.locator.locate_batch(reqs)
        self.assertEqual(singles, batched)

    def test_stale_cache_rejected_when_version_epoch_drifts_or_edition_invalidated(self) -> None:
        """TRAP-54: stale SQLite cache row is rejected and recomputed once an edition is invalidated."""
        req = HybridSearchRequest(
            examiner_id="EXM-CHEM-01",
            query_text="耐湿性硫化物固态电解质 H₂S释放量 离子电导率",
            query_digest="Q-CACHE-VER",
            as_of="2025-08-15T12:00:00Z",
            ipc_hints=("H01M",),
            use_cache=True,
        )
        first = self.locator.locate_single(req)
        self.assertEqual(first.cache_status, "MISS")
        self.assertTrue(any(h.edition_id == "PAT-CN2024101542-REV1" for h in first.hits))

        second = self.locator.locate_single(req)
        self.assertEqual(second.cache_status, "HIT")

        # Simulate a stale cache row surviving in SQLite while version_epoch has advanced
        old_acl, old_ver = self.db.get_epochs()
        self.versions.invalidate_edition(
            edition_id="PAT-CN2024101542-REV1",
            expected_lock_version=1,
            reason="applicant_withdrawal",
            target_status="WITHDRAWN",
        )
        # Re-insert a stale cache entry referencing the invalidated edition & old epoch
        import hashlib
        q_hash = hashlib.sha256(f"{req.query_digest}|{req.as_of}".encode("utf-8")).hexdigest()[:24]
        self.db.put_cache_entry(
            cache_key="STALE-INJECTED-KEY",
            examiner_id=req.examiner_id,
            query_hash=q_hash,
            acl_epoch=old_acl,
            version_epoch=old_ver,
            config_digest=self.locator.config.digest(),
            payload={
                "status_code": "OK",
                "candidate_chunk_count": 3,
                "hits": [h.to_dict() for h in first.hits],
            },
        )
        third = self.locator.locate_single(req)
        self.assertEqual(third.cache_status, "STALE_REJECTED")
        self.assertFalse(any(h.edition_id == "PAT-CN2024101542-REV1" for h in third.hits))
        self.assertIn("PAT-CN2024101542-REV1", third.blocked_edition_ids)

    def test_pre_filter_never_leaks_secret_chunks_to_public_examiner(self) -> None:
        """Secret wafer-bonding chunks never enter scoring or hit lists for a level-0 examiner."""
        req = HybridSearchRequest(
            examiner_id="EXM-PUB-03",
            query_text="低温Cu-Cu SiO₂ 混合键合 铜焊盘凹陷 双频莫尔条纹",
            query_digest="Q-LEAK-CHECK",
            as_of="2025-08-15T12:00:00Z",
            ipc_hints=("H01L",),
        )
        res = self.locator.locate_single(req)
        self.assertEqual(res.hits, ())
        self.assertIn("PAT-CN2024103977", res.denied_doc_ids)

    def test_retrieval_metrics_positive_calculation(self) -> None:
        """Verify Precision@k, Recall@k, MRR, and NDCG@k on valid non-empty rankings."""
        metrics = self.locator.evaluate_rankings(
            retrieved_doc_ids=["PAT-X", "PAT-CN2024100881", "PAT-CN2024101542"],
            relevant_doc_ids=["PAT-CN2024100881", "PAT-CN2024101542"],
            k=3,
        )
        self.assertEqual(metrics.status_code, "OK")
        self.assertAlmostEqual(metrics.precision_at_k, 2.0 / 3.0, places=5)
        self.assertAlmostEqual(metrics.recall_at_k, 1.0, places=5)
        self.assertAlmostEqual(metrics.mrr, 0.5, places=5)
        self.assertGreater(metrics.ndcg_at_k, 0.6)


if __name__ == "__main__":
    unittest.main()
