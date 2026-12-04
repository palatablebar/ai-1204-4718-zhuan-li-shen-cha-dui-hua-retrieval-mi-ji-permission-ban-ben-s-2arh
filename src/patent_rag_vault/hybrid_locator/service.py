"""Hybrid retrieval service enforcing ACL pre-filter, active editions, and epoch cache validation."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

from patent_rag_vault.acl_pre_filter.service import AclPreFilterService
from patent_rag_vault.clause_chunker.contracts import ClauseDocumentInput
from patent_rag_vault.clause_chunker.service import ClauseChunkerService
from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.hybrid_locator.contracts import (
    HybridSearchConfig,
    HybridSearchRequest,
    HybridSearchResult,
    RetrievalMetrics,
    RetrievedChunkHit,
)
from patent_rag_vault.hybrid_locator.ranker import (
    compute_retrieval_metrics,
    score_and_fuse_chunks,
)
from patent_rag_vault.version_invalidator.service import VersionInvalidatorService


class HybridLocatorService:
    """Executes ACL-pruned, version-live dual-path hybrid retrieval with SQLite epoch cache."""

    def __init__(
        self,
        vault_db: VaultDB,
        acl_service: AclPreFilterService,
        version_service: VersionInvalidatorService,
        chunker_service: ClauseChunkerService,
        config: HybridSearchConfig | None = None,
    ) -> None:
        self.vault_db = vault_db
        self.acl_service = acl_service
        self.version_service = version_service
        self.chunker_service = chunker_service
        self.config = config or HybridSearchConfig()

    def _build_cache_key(
        self,
        examiner_id: str,
        query_hash: str,
        acl_epoch: int,
        version_epoch: int,
        config_digest: str,
        as_of: str,
    ) -> str:
        raw = f"{examiner_id}|{query_hash}|{acl_epoch}|{version_epoch}|{config_digest}|{as_of}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def locate_single(
        self,
        request: HybridSearchRequest,
        config_override: HybridSearchConfig | None = None,
    ) -> HybridSearchResult:
        """Retrieve ranked patent clause chunks for a single examiner query."""
        cfg = config_override or self.config
        cfg_digest = cfg.digest()
        acl_epoch, version_epoch = self.vault_db.get_epochs()

        # Step 1: Mandatory pre-retrieval ACL pruning BEFORE any cache hit or scoring
        acl_decision = self.acl_service.pre_filter_documents(request.examiner_id)
        denied_doc_ids = tuple(rec.doc_id for rec in acl_decision.denied_records)
        if not acl_decision.permitted_doc_ids:
            return HybridSearchResult(
                examiner_id=request.examiner_id,
                query_text=request.query_text,
                status_code=acl_decision.status_code,
                cache_status="BYPASSED_UNAUTHORIZED",
                acl_epoch=acl_epoch,
                version_epoch=version_epoch,
                permitted_doc_count=0,
                active_edition_count=0,
                candidate_chunk_count=0,
                hits=(),
                denied_doc_ids=denied_doc_ids,
                blocked_edition_ids=(),
            )

        # Step 2: Live edition resolution & interception of withdrawn/expired editions
        edition_snapshot = self.version_service.resolve_active_editions(
            permitted_doc_ids=acl_decision.permitted_doc_ids,
            as_of=request.as_of,
        )
        blocked_edition_ids = tuple(blk.edition_id for blk in edition_snapshot.blocked_editions)
        active_edition_ids = {ed.edition_id for ed in edition_snapshot.active_editions}

        if not edition_snapshot.active_editions:
            return HybridSearchResult(
                examiner_id=request.examiner_id,
                query_text=request.query_text,
                status_code="NO_ACTIVE_EDITIONS",
                cache_status="BYPASSED_NO_ACTIVE_EDITIONS",
                acl_epoch=acl_epoch,
                version_epoch=version_epoch,
                permitted_doc_count=len(acl_decision.permitted_doc_ids),
                active_edition_count=0,
                candidate_chunk_count=0,
                hits=(),
                denied_doc_ids=denied_doc_ids,
                blocked_edition_ids=blocked_edition_ids,
            )

        # Step 3: Epoch-verified retrieval cache check with stale rejection (TRAP-54)
        cache_status = "MISS"
        query_hash = hashlib.sha256(
            f"{request.query_digest}|{request.as_of}".encode("utf-8")
        ).hexdigest()[:24]
        expected_cache_key = self._build_cache_key(
            request.examiner_id,
            query_hash,
            acl_epoch,
            version_epoch,
            cfg_digest,
            request.as_of,
        )

        if request.use_cache:
            existing_rows = self.vault_db.get_cache_entries_for_query(
                examiner_id=request.examiner_id,
                query_hash=query_hash,
                config_digest=cfg_digest,
            )
            stale_found = False
            for row in existing_rows:
                row_acl_epoch = int(row["acl_epoch"])
                row_ver_epoch = int(row["version_epoch"])
                payload = json.loads(str(row["payload_json"]))
                cached_hits = [RetrievedChunkHit.from_dict(h) for h in payload.get("hits", [])]
                contains_invalidated = any(
                    (hit.edition_id not in active_edition_ids) or (hit.doc_id in denied_doc_ids)
                    for hit in cached_hits
                )
                if (
                    row_acl_epoch != acl_epoch
                    or row_ver_epoch != version_epoch
                    or contains_invalidated
                ):
                    stale_found = True
                    self.vault_db.delete_cache_key(str(row["cache_key"]))
                    continue

                if str(row["cache_key"]) == expected_cache_key:
                    return HybridSearchResult(
                        examiner_id=request.examiner_id,
                        query_text=request.query_text,
                        status_code=str(payload["status_code"]),
                        cache_status="HIT",
                        acl_epoch=acl_epoch,
                        version_epoch=version_epoch,
                        permitted_doc_count=len(acl_decision.permitted_doc_ids),
                        active_edition_count=len(edition_snapshot.active_editions),
                        candidate_chunk_count=int(payload.get("candidate_chunk_count", 0)),
                        hits=tuple(cached_hits),
                        denied_doc_ids=denied_doc_ids,
                        blocked_edition_ids=blocked_edition_ids,
                    )
            if stale_found:
                cache_status = "STALE_REJECTED"

        # Step 4: Chunk ONLY active permitted editions and run dual-path hybrid scoring
        docs_by_id = {str(d["doc_id"]): d for d in self.vault_db.list_documents()}
        chunk_inputs: list[ClauseDocumentInput] = []
        for ed in edition_snapshot.active_editions:
            doc_meta = docs_by_id.get(ed.doc_id)
            if doc_meta is None:
                continue
            chunk_inputs.append(
                ClauseDocumentInput(
                    doc_id=ed.doc_id,
                    edition_id=ed.edition_id,
                    title=str(doc_meta["title"]),
                    ipc_class=str(doc_meta["ipc_class"]),
                    department_code=str(doc_meta["department_code"]),
                    security_level=int(doc_meta["security_level"]),
                    raw_text=ed.body_text,
                )
            )

        candidate_chunks = self.chunker_service.chunk_corpus(chunk_inputs)
        status_code, hits = score_and_fuse_chunks(
            query_text=request.query_text,
            chunks=candidate_chunks,
            config=cfg,
            ipc_hints=request.ipc_hints,
        )

        if request.use_cache:
            self.vault_db.put_cache_entry(
                cache_key=expected_cache_key,
                examiner_id=request.examiner_id,
                query_hash=query_hash,
                acl_epoch=acl_epoch,
                version_epoch=version_epoch,
                config_digest=cfg_digest,
                payload={
                    "status_code": status_code,
                    "candidate_chunk_count": len(candidate_chunks),
                    "hits": [hit.to_dict() for hit in hits],
                },
            )

        return HybridSearchResult(
            examiner_id=request.examiner_id,
            query_text=request.query_text,
            status_code=status_code,
            cache_status=cache_status,
            acl_epoch=acl_epoch,
            version_epoch=version_epoch,
            permitted_doc_count=len(acl_decision.permitted_doc_ids),
            active_edition_count=len(edition_snapshot.active_editions),
            candidate_chunk_count=len(candidate_chunks),
            hits=hits,
            denied_doc_ids=denied_doc_ids,
            blocked_edition_ids=blocked_edition_ids,
        )

    def locate_batch(
        self,
        requests: Sequence[HybridSearchRequest],
        config_override: HybridSearchConfig | None = None,
    ) -> tuple[HybridSearchResult, ...]:
        """Run batch retrieval with strict single-vs-batch ranking invariance (TRAP-53)."""
        return tuple(self.locate_single(req, config_override=config_override) for req in requests)

    def evaluate_rankings(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_doc_ids: Sequence[str],
        k: int = 5,
    ) -> RetrievalMetrics:
        """Compute zero-division safe retrieval evaluation metrics."""
        return compute_retrieval_metrics(retrieved_doc_ids, relevant_doc_ids, k=k)
