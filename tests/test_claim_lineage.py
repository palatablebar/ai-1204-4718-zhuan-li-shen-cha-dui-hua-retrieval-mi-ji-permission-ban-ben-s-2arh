"""TRAP-55 tests: dependent-claim lineage graph, parent-core retrieval bridge, and
quota-resistant parent/root citation provenance verified through the Q&A entry.

The acceptance bar (task brief):
- 从属权项检索与词项命中核验衔接所依赖独立权项核心特征；
- 不用“主权项全文并入从属块”的朴素索引（会稀释从属特征排序精度），而是结构化主从链 +
  折扣父权特征桥接；
- 引证配额收紧（max_citations=1）并顶住 hits[:3] 上下文截断时，仍守住主从权项溯源完整与
  字符级原文 Offset；
- 经问答入口（HTTP /api/ask 与 CLI ask）验收。
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from patent_rag_vault.citation_grounder import (
    CalibrationPair,
    CitationGrounderService,
    GroundingPolicy,
)
from patent_rag_vault.clause_chunker import (
    ClauseChunk,
    ClauseChunkerService,
    ClauseDocumentInput,
    ClaimLineageAnchor,
    extract_parent_claim_numbers,
)
from patent_rag_vault.clause_chunker.parser import fold_for_indexing
from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.hybrid_locator.contracts import HybridSearchConfig
from patent_rag_vault.hybrid_locator.ranker import score_and_fuse_chunks
from patent_rag_vault.rag_tribunal.service import RagTribunalService
from patent_rag_vault.server import dispatch_request

ROOT = Path(__file__).resolve().parents[1]
LINEAGE_PACK = ROOT / "sample_data" / "patent_claim_lineage_pack.json"
BASELINE_PATH = ROOT / "sample_data" / "patent_corpus_baseline.json"
POLICY_PATH = ROOT / "configs" / "vault_policy.json"
TIGHT_POLICY_PATH = ROOT / "configs" / "vault_policy_lineage_tight.json"

CHAIN_QUERY = (
    "权利要求3所述的复合正极极片，其单晶LiNi₀.₈Co₀.₁Mn₀.₁O₂颗粒的D₅₀粒径、"
    "比表面积以及循环１０００次后容量保持率分别是多少？"
)
BRIDGE_QUERY = (
    "硫化物固态电解质Li₆PS₅Cl质量占比２２～３０％且孔隙率１２～１８％的复合正极极片，"
    "其LiNbO₃离子传导缓冲层的原子层沉积工艺参数是什么？"
)


def load_lineage_edition() -> tuple[dict, dict, str]:
    pack = json.loads(LINEAGE_PACK.read_text(encoding="utf-8"))
    doc = pack["patent_documents"][0]
    edition = doc["editions"][0]
    return doc, edition, edition["body_text"]


def make_lineage_tribunal(db: VaultDB, policy_path: Path) -> RagTribunalService:
    db.seed_from_baseline_file(LINEAGE_PACK)
    return RagTribunalService.from_vault_and_policy(vault_db=db, policy_path=policy_path)


class TestClaimLineageParsing(unittest.TestCase):
    """M1 claim dependency graph parsing and exact-offset anchor enrichment."""

    def test_chain_multi_parent_range_fullwidth_and_english_refs(self) -> None:
        """Dependency syntax across chains, enumerations, ranges, fullwidth digits, English."""
        chain_text = (
            "【权利要求1】一种齿轮箱，包括壳体与齿轮组。\n"
            "【权利要求2】根据权利要求1所述的齿轮箱，其特征在于齿轮表面设有耐磨涂层。\n"
            "【权利要求3】根据权利要求2所述的齿轮箱，其特征在于涂层厚度为５μｍ。\n"
        )
        doc = ClauseDocumentInput(
            doc_id="P-T", edition_id="E-T", title="t", ipc_class="F16H",
            department_code="D", security_level=0, raw_text=chain_text,
        )
        lineage = ClauseChunkerService().parse_claim_lineage(doc)
        nodes = {node.claim_number: node for node in lineage.nodes}
        self.assertEqual(nodes[1].parent_claim_numbers, ())
        self.assertTrue(nodes[1].is_independent)
        self.assertEqual(nodes[2].parent_claim_numbers, (1,))
        self.assertEqual(nodes[3].parent_claim_numbers, (2,))
        self.assertEqual(nodes[3].root_claim_number, 1)
        self.assertEqual(nodes[3].ancestor_claim_numbers, (2, 1))
        self.assertEqual(nodes[3].lineage_depth, 2)

        range_text = (
            "【权利要求1】装置A。\n【权利要求2】装置B。\n【权利要求3】装置C。\n"
            "【权利要求4】装置D。\n【权利要求5】装置E。\n"
            "【权利要求6】根据权利要求1、2至4或5所述的装置，其特征在于含阀组。"
        )
        self.assertEqual(
            extract_parent_claim_numbers(range_text, 6),
            (1, 2, 3, 4, 5),
        )
        self.assertEqual(
            extract_parent_claim_numbers(
                "Claim 3. A chip according to claim 1 and claim 2.", 3
            ),
            (1, 2),
        )
        self.assertEqual(
            extract_parent_claim_numbers("【权利要求２】根据权利要求１所述的材料。", 2),
            (1,),
        )

    def test_pack_lineage_graph_and_exact_anchor_offsets(self) -> None:
        """The shipped acceptance pack yields 3->2->1 chain and 1-or-2 multi-parent."""
        doc_meta, edition, raw = load_lineage_edition()
        doc = ClauseDocumentInput(
            doc_id=doc_meta["doc_id"],
            edition_id=edition["edition_id"],
            title=doc_meta["title"],
            ipc_class=doc_meta["ipc_class"],
            department_code=doc_meta["department_code"],
            security_level=doc_meta["security_level"],
            raw_text=raw,
        )
        service = ClauseChunkerService(max_chunk_chars=260, overlap_sentences=1)
        report = service.chunk_edition(doc)
        self.assertTrue(report.verification.all_exact)

        lineage = service.parse_claim_lineage(doc)
        nodes = {node.claim_number: node for node in lineage.nodes}
        self.assertEqual(nodes[3].parent_claim_numbers, (2,))
        self.assertEqual(nodes[3].root_claim_number, 1)
        self.assertEqual(nodes[3].ancestor_claim_numbers, (2, 1))
        self.assertEqual(nodes[4].parent_claim_numbers, (1, 2))
        self.assertEqual(nodes[4].root_claim_number, 1)

        chunks_by_claim: dict[int, list] = {}
        for chunk in report.chunks:
            if chunk.claim_number is not None:
                chunks_by_claim.setdefault(chunk.claim_number, []).append(chunk)

        claim3_chunks = chunks_by_claim[3]
        self.assertEqual(len(claim3_chunks), 1)
        anchors = claim3_chunks[0].lineage_anchors
        self.assertEqual([a.claim_number for a in anchors], [2, 1])
        self.assertEqual(anchors[0].relation, "DIRECT_PARENT")
        self.assertEqual(anchors[1].relation, "ROOT_INDEPENDENT")
        for anchor in anchors:
            self.assertEqual(raw[anchor.char_start : anchor.char_end], anchor.excerpt)
            canonical = next(c for c in report.chunks if c.chunk_id == anchor.chunk_id)
            self.assertEqual(raw[canonical.char_start : canonical.char_end], canonical.verbatim_text)

    def test_child_chunk_text_is_not_merged_with_parent_full_text(self) -> None:
        """TRAP-55 anti-pattern guard: child normalized text stays own-feature only."""
        doc_meta, edition, raw = load_lineage_edition()
        doc = ClauseDocumentInput(
            doc_id=doc_meta["doc_id"], edition_id=edition["edition_id"],
            title=doc_meta["title"], ipc_class=doc_meta["ipc_class"],
            department_code=doc_meta["department_code"],
            security_level=doc_meta["security_level"], raw_text=raw,
        )
        report = ClauseChunkerService(max_chunk_chars=260).chunk_edition(doc)
        claim3 = next(c for c in report.chunks if c.claim_number == 3)
        # Parent-1-exclusive core terms must NOT be copied into the child's indexed text.
        self.assertNotIn("孔隙率", claim3.normalized_search_text)
        self.assertNotIn("质量占比", claim3.normalized_search_text)
        # The bridge surface is carried separately as anchors with exact offsets.
        self.assertTrue(claim3.lineage_anchors)
        self.assertTrue(all(a.excerpt for a in claim3.lineage_anchors))

    def test_long_parent_claim_split_anchor_points_to_first_canonical_chunk(self) -> None:
        """When a long parent claim spans chunks, the ancestor anchor uses its first chunk."""
        long_parent = (
            "【权利要求1】一种长结构专利，其特征在于包含第一节段的磁悬浮轴承组件与第二节段的"
            "超音速喷管，以及第三节段的多级冷却通道，各节段之间通过法兰密封连接并耐受高温。"
        ) * 2 + "\n【权利要求2】根据权利要求1所述的长结构专利，其特征在于增设纳米涂层。"
        doc = ClauseDocumentInput(
            doc_id="P-LONG", edition_id="E-LONG", title="长", ipc_class="F01D",
            department_code="D", security_level=0, raw_text=long_parent,
        )
        report = ClauseChunkerService(max_chunk_chars=80, overlap_sentences=0).chunk_edition(doc)
        self.assertGreater(len([c for c in report.chunks if c.claim_number == 1]), 1)
        child = next(c for c in report.chunks if c.claim_number == 2)
        root_anchor = next(a for a in child.lineage_anchors if a.claim_number == 1)
        first_parent = next(
            c for c in report.chunks if c.claim_number == 1 and c.chunk_index
            == min(c.chunk_index for c in report.chunks if c.claim_number == 1)
        )
        self.assertEqual(root_anchor.chunk_id, first_parent.chunk_id)
        self.assertEqual(long_parent[root_anchor.char_start : root_anchor.char_end], root_anchor.excerpt)
        self.assertTrue(report.verification.all_exact)


class TestLineageRetrievalBridge(unittest.TestCase):
    """M4 discounted parent-core bridge recall while preserving child ranking precision."""

    def _synthetic_chunks(self):
        parent_text = (
            "【权利要求1】一种涡轮装置，包括壳体，其核心特征为磁悬浮轴承与超音速喷管，"
            "工作温度控制在８００℃。"
        )
        child_text = (
            "【权利要求2】根据权利要求1所述的涡轮装置，其特征在于还包括纳米涂层散热层，"
            "涂层厚度为２μｍ。"
        )
        parent = ClauseChunk(
            chunk_id="E::C000", doc_id="P", edition_id="E", section_kind="CLAIM",
            section_label="权利要求1", chunk_index=0,
            char_start=0, char_end=len(parent_text), verbatim_text=parent_text,
            normalized_search_text=fold_for_indexing(parent_text),
            ipc_class="F01D", security_level=0, department_code="D",
            claim_number=1,
        )
        child = ClauseChunk(
            chunk_id="E::C001", doc_id="P", edition_id="E", section_kind="CLAIM",
            section_label="权利要求2", chunk_index=1,
            char_start=len(parent_text) + 1, char_end=len(parent_text) + 1 + len(child_text),
            verbatim_text=child_text, normalized_search_text=fold_for_indexing(child_text),
            ipc_class="F01D", security_level=0, department_code="D",
            claim_number=2, parent_claim_numbers=(1,), root_claim_number=1,
            claim_lineage_depth=1,
            lineage_anchors=(
                ClaimLineageAnchor(
                    claim_number=1, chunk_id="E::C000", char_start=0,
                    char_end=len(parent_text), excerpt=parent_text,
                    relation="ROOT_INDEPENDENT",
                ),
            ),
        )
        return parent, child

    def test_parent_core_query_recalls_dependent_only_via_bridge(self) -> None:
        parent, child = self._synthetic_chunks()
        query = "磁悬浮轴承和超音速喷管的工作温度是多少？"

        on_status, on_hits = score_and_fuse_chunks(
            query, [parent, child], HybridSearchConfig(top_k=5, lineage_bridge_enabled=True)
        )
        self.assertEqual(on_status, "OK")
        self.assertIn("E::C001", [h.chunk_id for h in on_hits])
        child_hit = next(h for h in on_hits if h.chunk_id == "E::C001")
        self.assertTrue(child_hit.lineage_matched_terms)

        off_status, off_hits = score_and_fuse_chunks(
            query, [parent, child], HybridSearchConfig(top_k=5, lineage_bridge_enabled=False)
        )
        self.assertEqual(off_status, "OK")
        self.assertNotIn("E::C001", [h.chunk_id for h in off_hits])

    def test_child_distinctive_query_keeps_dependent_rank_first(self) -> None:
        """Discounted bridge must not let parent signal dilute the child's own feature ranking."""
        parent, child = self._synthetic_chunks()
        query = "纳米涂层散热层的涂层厚度是多少？"
        status, hits = score_and_fuse_chunks(
            query, [parent, child], HybridSearchConfig(top_k=5, lineage_bridge_weight=0.35)
        )
        self.assertEqual(status, "OK")
        self.assertEqual(hits[0].chunk_id, "E::C001")

    def test_pack_bridge_surfaces_dependent_chunks_for_parent_core_terms(self) -> None:
        doc_meta, edition, raw = load_lineage_edition()
        doc = ClauseDocumentInput(
            doc_id=doc_meta["doc_id"], edition_id=edition["edition_id"],
            title=doc_meta["title"], ipc_class=doc_meta["ipc_class"],
            department_code=doc_meta["department_code"],
            security_level=doc_meta["security_level"], raw_text=raw,
        )
        chunks = ClauseChunkerService(max_chunk_chars=260).chunk_corpus([doc])
        query = "复合正极层孔隙率与硫化物固态电解质质量占比参数"
        status, hits = score_and_fuse_chunks(
            query, chunks, HybridSearchConfig(top_k=6), ipc_hints=("H01M",)
        )
        self.assertEqual(status, "OK")
        ids = [h.chunk_id for h in hits]
        # The dependent claim 2/3 chunks are reachable through the parent-core bridge.
        self.assertTrue(any(cid.endswith("::C001") for cid in ids))
        bridged = [h for h in hits if h.lineage_matched_terms]
        self.assertTrue(bridged)


class TestClaimLineageQaAcceptance(unittest.TestCase):
    """Acceptance through the Q&A entry: HTTP dispatcher and CLI ask."""

    def setUp(self) -> None:
        self.db = VaultDB(":memory:")
        self.tight_tribunal = make_lineage_tribunal(self.db, TIGHT_POLICY_PATH)
        self.lineage_default_db = VaultDB(":memory:")
        self.lineage_default_tribunal = make_lineage_tribunal(
            self.lineage_default_db, POLICY_PATH
        )
        self.default_db = VaultDB(":memory:")
        self.default_db.seed_from_baseline_file(BASELINE_PATH)
        self.default_tribunal = RagTribunalService.from_vault_and_policy(
            vault_db=self.default_db, policy_path=POLICY_PATH
        )

    def tearDown(self) -> None:
        self.db.close()
        self.lineage_default_db.close()
        self.default_db.close()

    def _ask_http(self, tribunal, body):
        code, payload = dispatch_request(tribunal, "POST", "/api/ask", body)
        self.assertEqual(code, 200, payload)
        return payload

    def test_http_ask_tight_quota_preserves_full_chain_and_offsets(self) -> None:
        """max_citations=1 + top hit = claim 3 still returns 3->2->1 with exact offsets."""
        resp = self._ask_http(
            self.tight_tribunal,
            {
                "session_id": "LIN-HTTP-TIGHT",
                "examiner_id": "EXM-CLAIM-LIN-01",
                "as_of": "2025-08-15T12:00:00Z",
                "current_query": CHAIN_QUERY,
                "use_cache": False,
            },
        )
        self.assertEqual(resp["answer_status"], "GROUNDED_ANSWER")
        self.assertTrue(resp["all_offsets_verified"])

        roles = {(c["claim_number"], c["lineage_role"]) for c in resp["citations"]}
        self.assertIn((3, "PRIMARY"), roles)
        self.assertIn((2, "DIRECT_PARENT"), roles)
        self.assertIn((1, "ROOT_INDEPENDENT"), roles)
        primary = [c for c in resp["citations"] if c["lineage_role"] == "PRIMARY"]
        self.assertEqual([c["claim_number"] for c in primary], [3])
        self.assertEqual(len(resp["citations"]), 3)

        _, edition, raw = load_lineage_edition()
        for cit in resp["citations"]:
            self.assertEqual(raw[cit["char_start"] : cit["char_end"]], cit["excerpt"])
            self.assertTrue(cit["offset_verified"])

        links = resp["lineage_links"]
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["primary_claim_number"], 3)
        self.assertEqual(links[0]["root_claim_number"], 1)
        self.assertEqual([a["claim_number"] for a in links[0]["ancestors"]], [2, 1])
        self.assertTrue(all(a["offset_verified"] for a in links[0]["ancestors"]))
        # The answer text itself carries the human/QA-visible provenance chain.
        self.assertIn("权利要求3→权利要求2→权利要求1", resp["answer_text"])

    def test_http_ask_default_quota_bridge_query_traces_lineage(self) -> None:
        resp = self._ask_http(
            self.lineage_default_tribunal,
            {
                "session_id": "LIN-HTTP-BRIDGE",
                "examiner_id": "EXM-CLAIM-LIN-01",
                "as_of": "2025-08-15T12:00:00Z",
                "current_query": BRIDGE_QUERY,
                "use_cache": False,
            },
        )
        self.assertEqual(resp["answer_status"], "GROUNDED_ANSWER")
        claim_numbers = {c["claim_number"] for c in resp["citations"]}
        self.assertTrue({1, 2}.issubset(claim_numbers))
        self.assertTrue(resp["lineage_links"])
        _, _, raw = load_lineage_edition()
        for cit in resp["citations"]:
            self.assertEqual(raw[cit["char_start"] : cit["char_end"]], cit["excerpt"])

    def test_baseline_qa_query_now_cites_upstream_independent_claim(self) -> None:
        """The exact baseline dialogue that used to cut 权利要求1 at rank #4 must cite it."""
        resp = self._ask_http(
            self.default_tribunal,
            {
                "session_id": "LIN-BASELINE-REG",
                "examiner_id": "EXM-CHEM-01",
                "as_of": "2025-08-15T12:00:00Z",
                "history": [
                    {
                        "role": "examiner",
                        "text": "请核查专利CN202410088123.4中关于LiNi₀.₈Co₀.₁Mn₀.₁O₂正极材料的双层包覆权利要求。",
                    }
                ],
                "current_query": "该正极材料的残余Li₂CO₃质量分数和界面阻抗降幅具体是多少？",
                "use_cache": False,
            },
        )
        self.assertEqual(resp["answer_status"], "GROUNDED_ANSWER")
        self.assertTrue(resp["all_offsets_verified"])
        parent_cits = [
            c
            for c in resp["citations"]
            if c["edition_id"] == "PAT-CN2024100881-REV2"
            and c["chunk_id"] == "PAT-CN2024100881-REV2::C000"
            and c["claim_number"] == 1
        ]
        self.assertEqual(len(parent_cits), 1)
        self.assertEqual(parent_cits[0]["lineage_role"], "DIRECT_PARENT")

        pack = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        raw_texts = {
            ed["edition_id"]: ed["body_text"]
            for doc in pack["patent_documents"]
            for ed in doc["editions"]
        }
        for cit in resp["citations"]:
            self.assertEqual(
                raw_texts[cit["edition_id"]][cit["char_start"] : cit["char_end"]],
                cit["excerpt"],
            )

    def test_cli_ask_entry_accepts_corpus_and_tight_policy(self) -> None:
        """`python -m patent_rag_vault.cli ask --corpus ... --policy ...` emits the chain."""
        from patent_rag_vault import cli

        with tempfile.TemporaryDirectory(prefix="lin_cli_") as tmp:
            db_path = str(Path(tmp) / "cli_lineage.sqlite3")
            argv = [
                "ask",
                "--examiner", "EXM-CLAIM-LIN-01",
                "--query", CHAIN_QUERY,
                "--db", db_path,
                "--corpus", str(LINEAGE_PACK),
                "--policy", str(TIGHT_POLICY_PATH),
                "--session", "LIN-CLI-ACCEPT",
            ]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = cli.main(argv)
            self.assertEqual(exit_code, 0)
            receipt = json.loads(stdout.getvalue())
        self.assertEqual(receipt["answer_status"], "GROUNDED_ANSWER")
        chain = [
            (c["claim_number"], c["lineage_role"])
            for c in receipt["citations"]
        ]
        self.assertIn((3, "PRIMARY"), chain)
        self.assertIn((2, "DIRECT_PARENT"), chain)
        self.assertIn((1, "ROOT_INDEPENDENT"), chain)
        self.assertTrue(all(c["offset_verified"] for c in receipt["citations"]))

    def test_batch_ask_matches_single_and_keeps_lineage(self) -> None:
        items = [
            {
                "session_id": "LIN-BATCH-1",
                "examiner_id": "EXM-CLAIM-LIN-01",
                "as_of": "2025-08-15T12:00:00Z",
                "current_query": CHAIN_QUERY,
                "use_cache": False,
            },
            {
                "session_id": "LIN-BATCH-2",
                "examiner_id": "EXM-CLAIM-LIN-01",
                "as_of": "2025-08-15T12:00:00Z",
                "current_query": BRIDGE_QUERY,
                "use_cache": False,
            },
        ]
        singles = [self._ask_http(self.tight_tribunal, item) for item in items]
        code, batch = dispatch_request(
            self.tight_tribunal, "POST", "/api/ask/batch", {"requests": items}
        )
        self.assertEqual(code, 200)
        self.assertEqual(batch["count"], 2)
        for single, batched in zip(singles, batch["receipts"]):
            self.assertEqual(single["hits"], batched["hits"])
            self.assertEqual(single["citations"], batched["citations"])
            self.assertEqual(single["lineage_links"], batched["lineage_links"])

    def test_cache_hit_roundtrip_preserves_lineage_chain(self) -> None:
        """Lineage anchors survive SQLite retrieval-cache serialization and HIT reconstruction."""
        req_body = {
            "session_id": "LIN-CACHE-CHAIN",
            "examiner_id": "EXM-CLAIM-LIN-01",
            "as_of": "2025-08-15T12:00:00Z",
            "current_query": CHAIN_QUERY,
            "use_cache": True,
        }
        first = self._ask_http(self.lineage_default_tribunal, req_body)
        # dispatch_request returns the receipt dict; cache status is carried in the receipt.
        self.assertEqual(first["cache_status"], "MISS")
        second = self._ask_http(self.lineage_default_tribunal, req_body)
        self.assertEqual(second["cache_status"], "HIT")
        self.assertEqual(second["citations"], first["citations"])
        self.assertEqual(second["lineage_links"], first["lineage_links"])
        chain = [(c["claim_number"], c["lineage_role"]) for c in second["citations"]]
        self.assertIn((3, "PRIMARY"), chain)
        self.assertIn((2, "DIRECT_PARENT"), chain)
        self.assertIn((1, "ROOT_INDEPENDENT"), chain)
        self.assertTrue(all(c["offset_verified"] for c in second["citations"]))


class TestLineagePolicyPreservation(unittest.TestCase):
    """Calibration refit must not reset a tightened citation quota or lineage switches."""

    def test_calibrate_keeps_tight_quota_and_lineage_knobs(self) -> None:
        service = CitationGrounderService(
            policy=GroundingPolicy(
                temperature=2.0,
                max_citations=1,
                evidence_context_chunks=2,
                include_lineage_ancestor_citations=False,
                max_lineage_companions=2,
            )
        )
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
        report = service.calibrate_temperature(pairs, apply_fitted=True)
        self.assertEqual(report.status_code, "CALIBRATED")
        self.assertGreater(service.policy.temperature, 1.0)
        self.assertEqual(service.policy.max_citations, 1)
        self.assertEqual(service.policy.evidence_context_chunks, 2)
        self.assertFalse(service.policy.include_lineage_ancestor_citations)
        self.assertEqual(service.policy.max_lineage_companions, 2)


if __name__ == "__main__":
    unittest.main()
