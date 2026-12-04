"""Full-pipeline RAG tribunal coordinator wiring all six upstream patent modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from patent_rag_vault.acl_pre_filter.service import AclPreFilterService
from patent_rag_vault.citation_grounder.contracts import CalibrationPair, GroundingPolicy
from patent_rag_vault.citation_grounder.service import CitationGrounderService
from patent_rag_vault.clause_chunker.service import ClauseChunkerService
from patent_rag_vault.core.vault_db import VaultDB, load_policy_config
from patent_rag_vault.hybrid_locator.contracts import HybridSearchConfig, HybridSearchRequest
from patent_rag_vault.hybrid_locator.service import HybridLocatorService
from patent_rag_vault.rag_tribunal.contracts import (
    PropagationActionReport,
    TribunalAuditSummary,
    TribunalQueryRequest,
    TribunalReceipt,
)
from patent_rag_vault.rag_tribunal.docket import (
    build_audit_summary,
    compute_receipt_id,
    extract_comparable_signature,
)
from patent_rag_vault.turn_rewriter.contracts import RewriteRequest
from patent_rag_vault.turn_rewriter.service import TurnRewriterService
from patent_rag_vault.version_invalidator.service import VersionInvalidatorService


class RagTribunalService:
    """Orchestrates patent conversational retrieval, security pruning, and audit logging."""

    def __init__(
        self,
        vault_db: VaultDB,
        chunker: ClauseChunkerService,
        rewriter: TurnRewriterService,
        acl_filter: AclPreFilterService,
        version_invalidator: VersionInvalidatorService,
        hybrid_locator: HybridLocatorService,
        citation_grounder: CitationGrounderService,
    ) -> None:
        self.vault_db = vault_db
        self.chunker = chunker
        self.rewriter = rewriter
        self.acl_filter = acl_filter
        self.version_invalidator = version_invalidator
        self.hybrid_locator = hybrid_locator
        self.citation_grounder = citation_grounder

    @classmethod
    def from_vault_and_policy(
        cls,
        vault_db: VaultDB,
        policy_path: str | Path | None = None,
    ) -> RagTribunalService:
        """Instantiate the complete 7-module pipeline from a VaultDB and JSON policy."""
        policy = load_policy_config(policy_path)
        chunk_cfg = policy["chunker"]
        rewrite_cfg = policy["rewriter"]
        ret_cfg = policy["retrieval"]
        cal_cfg = policy["calibration"]

        chunker = ClauseChunkerService(
            max_chunk_chars=int(chunk_cfg["max_chunk_chars"]),
            overlap_sentences=int(chunk_cfg["overlap_sentences"]),
        )
        rewriter = TurnRewriterService(
            max_history_turns=int(rewrite_cfg["max_history_turns"]),
            enable_ipc_expansion=bool(rewrite_cfg["enable_ipc_expansion"]),
        )
        acl_filter = AclPreFilterService(vault_db)
        version_invalidator = VersionInvalidatorService(vault_db)
        search_config = HybridSearchConfig(
            bm25_k1=float(ret_cfg["bm25_k1"]),
            bm25_b=float(ret_cfg["bm25_b"]),
            rrf_k=int(ret_cfg["rrf_k"]),
            lexical_weight=float(ret_cfg["lexical_weight"]),
            vector_weight=float(ret_cfg["vector_weight"]),
            quantile_blend=float(ret_cfg["quantile_blend"]),
            top_k=int(ret_cfg["top_k"]),
            lineage_bridge_enabled=bool(ret_cfg.get("lineage_bridge_enabled", True)),
            lineage_bridge_weight=float(ret_cfg.get("lineage_bridge_weight", 0.35)),
        )
        hybrid_locator = HybridLocatorService(
            vault_db=vault_db,
            acl_service=acl_filter,
            version_service=version_invalidator,
            chunker_service=chunker,
            config=search_config,
        )
        grounding_policy = GroundingPolicy(
            temperature=float(cal_cfg["default_temperature"]),
            ece_bins=int(cal_cfg["ece_bins"]),
            refusal_confidence_threshold=float(cal_cfg["refusal_confidence_threshold"]),
            min_term_coverage=float(cal_cfg["min_term_coverage"]),
            max_citations=int(cal_cfg.get("max_citations", 3)),
            evidence_context_chunks=int(cal_cfg.get("evidence_context_chunks", 6)),
            include_lineage_ancestor_citations=bool(
                cal_cfg.get("include_lineage_ancestor_citations", True)
            ),
            max_lineage_companions=int(cal_cfg.get("max_lineage_companions", 4)),
        )
        citation_grounder = CitationGrounderService(policy=grounding_policy)
        return cls(
            vault_db=vault_db,
            chunker=chunker,
            rewriter=rewriter,
            acl_filter=acl_filter,
            version_invalidator=version_invalidator,
            hybrid_locator=hybrid_locator,
            citation_grounder=citation_grounder,
        )

    def calibrate_grounder(self, raw_pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Calibrate citation grounder temperature on validation logit-label pairs."""
        pairs = [
            CalibrationPair(raw_logit=float(item["raw_logit"]), label=int(item["label"]))
            for item in raw_pairs
        ]
        report = self.citation_grounder.calibrate_temperature(pairs, apply_fitted=True)
        return report.to_dict()

    def examine_turn(
        self,
        request: TribunalQueryRequest,
        persist_receipt: bool = True,
    ) -> TribunalReceipt:
        """Execute a complete multi-turn patent examination retrieval and grounding turn."""
        request.validate()
        rewritten = self.rewriter.rewrite_single(
            RewriteRequest(
                session_id=request.session_id,
                examiner_id=request.examiner_id,
                current_query=request.current_query,
                history=request.history,
            )
        )

        acl_decision = self.acl_filter.pre_filter_documents(request.examiner_id)
        edition_snapshot = self.version_invalidator.resolve_active_editions(
            permitted_doc_ids=acl_decision.permitted_doc_ids,
            as_of=request.as_of,
        )

        search_result = self.hybrid_locator.locate_single(
            HybridSearchRequest(
                examiner_id=request.examiner_id,
                query_text=rewritten.rewritten_query,
                query_digest=rewritten.query_digest,
                as_of=request.as_of,
                ipc_hints=rewritten.inferred_ipc_hints,
                use_cache=request.use_cache,
            )
        )

        edition_raw_texts = {
            ed.edition_id: ed.body_text for ed in edition_snapshot.active_editions
        }
        grounded = self.citation_grounder.ground_search_result(
            search_result=search_result,
            edition_raw_texts=edition_raw_texts,
        )

        receipt_id = compute_receipt_id(
            session_id=request.session_id,
            examiner_id=request.examiner_id,
            turn_index=request.turn_index,
            query_digest=rewritten.query_digest,
            acl_epoch=search_result.acl_epoch,
            version_epoch=search_result.version_epoch,
            as_of=request.as_of,
        )

        receipt = TribunalReceipt(
            receipt_id=receipt_id,
            session_id=request.session_id,
            examiner_id=request.examiner_id,
            turn_index=request.turn_index,
            as_of=request.as_of,
            original_query=rewritten.original_query,
            rewritten_query=rewritten.rewritten_query,
            coreference_applied=rewritten.coreference_applied,
            acl_status=acl_decision.status_code,
            retrieval_status=search_result.status_code,
            cache_status=search_result.cache_status,
            answer_status=grounded.answer_status,
            answer_text=grounded.answer_text,
            refusal_reason=grounded.refusal_reason,
            acl_epoch=search_result.acl_epoch,
            version_epoch=search_result.version_epoch,
            raw_confidence=grounded.raw_confidence,
            calibrated_confidence=grounded.calibrated_confidence,
            term_coverage=grounded.term_coverage,
            all_offsets_verified=grounded.all_offsets_verified,
            citations=tuple(cit.to_dict() for cit in grounded.citations),
            hits=tuple(hit.to_dict() for hit in search_result.hits),
            denied_docs=tuple(rec.to_dict() for rec in acl_decision.denied_records),
            blocked_editions=tuple(blk.to_dict() for blk in edition_snapshot.blocked_editions),
            lineage_links=grounded.lineage_links,
        )

        if persist_receipt:
            self.vault_db.save_tribunal_receipt(
                receipt_id=receipt.receipt_id,
                session_id=receipt.session_id,
                examiner_id=receipt.examiner_id,
                turn_index=receipt.turn_index,
                rewritten_query=receipt.rewritten_query,
                status_code=receipt.retrieval_status,
                answer_status=receipt.answer_status,
                acl_epoch=receipt.acl_epoch,
                version_epoch=receipt.version_epoch,
                citations=list(receipt.citations),
                blocked_docs=list(receipt.denied_docs),
                payload=receipt.to_dict(),
            )
        return receipt

    def examine_batch(
        self,
        requests: Sequence[TribunalQueryRequest],
        persist_receipt: bool = True,
    ) -> tuple[TribunalReceipt, ...]:
        """Run a batch of examination queries preserving strict single-vs-batch invariance."""
        return tuple(
            self.examine_turn(req, persist_receipt=persist_receipt)
            for req in requests
        )

    def verify_end_to_end_batch_invariance(
        self,
        requests: Sequence[TribunalQueryRequest],
    ) -> bool:
        """Verify single execution and batch execution match on all scores and citations (TRAP-53)."""
        no_cache_reqs = [
            TribunalQueryRequest(
                session_id=req.session_id,
                examiner_id=req.examiner_id,
                current_query=req.current_query,
                as_of=req.as_of,
                history=req.history,
                turn_index=req.turn_index,
                use_cache=False,
            )
            for req in requests
        ]
        singles = [
            extract_comparable_signature(self.examine_turn(req, persist_receipt=False))
            for req in no_cache_reqs
        ]
        batched = [
            extract_comparable_signature(rcp)
            for rcp in self.examine_batch(no_cache_reqs, persist_receipt=False)
        ]
        return singles == batched

    def invalidate_edition_and_propagate(
        self,
        edition_id: str,
        expected_lock_version: int,
        reason: str,
        target_status: str = "INVALIDATED",
    ) -> PropagationActionReport:
        """Invalidate a patent edition and propagate version_epoch + cache purge across modules."""
        mutation = self.version_invalidator.invalidate_edition(
            edition_id=edition_id,
            expected_lock_version=expected_lock_version,
            reason=reason,
            target_status=target_status,
        )
        acl_epoch, version_epoch = self.vault_db.get_epochs()
        return PropagationActionReport(
            action_type="EDITION_INVALIDATION",
            target_id=mutation.edition_id,
            new_lock_version=mutation.new_lock_version,
            acl_epoch=acl_epoch,
            version_epoch=version_epoch,
            purged_cache_entries=mutation.purged_cache_entries,
            tombstone_id=mutation.tombstone_id,
            status=mutation.status,
        )

    def revoke_acl_and_propagate(
        self,
        examiner_id: str,
        expected_lock_version: int,
        reason: str,
    ) -> PropagationActionReport:
        """Revoke an examiner's ACL clearance and propagate acl_epoch + cache purge."""
        mutation = self.acl_filter.revoke_clearance(
            examiner_id=examiner_id,
            expected_lock_version=expected_lock_version,
            reason=reason,
        )
        acl_epoch, version_epoch = self.vault_db.get_epochs()
        return PropagationActionReport(
            action_type="ACL_REVOCATION",
            target_id=mutation.examiner_id,
            new_lock_version=mutation.new_lock_version,
            acl_epoch=acl_epoch,
            version_epoch=version_epoch,
            purged_cache_entries=mutation.purged_cache_entries,
            tombstone_id=mutation.tombstone_id,
            status=mutation.action,
        )

    def audit_docket(self, limit: int = 100) -> TribunalAuditSummary:
        """Compute compliance and provenance metrics across stored receipts and tombstones."""
        receipts = self.vault_db.list_tribunal_receipts(limit=limit)
        tombstones = self.vault_db.list_tombstones()
        acl_epoch, version_epoch = self.vault_db.get_epochs()
        return build_audit_summary(
            receipt_rows=receipts,
            tombstone_rows=tombstones,
            acl_epoch=acl_epoch,
            version_epoch=version_epoch,
        )
