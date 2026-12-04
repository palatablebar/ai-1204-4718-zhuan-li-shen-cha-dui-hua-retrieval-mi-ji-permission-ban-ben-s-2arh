"""Public service facade for deterministic multi-turn query rewriting."""

from __future__ import annotations

import hashlib
from typing import Sequence

from patent_rag_vault.turn_rewriter.contracts import (
    BatchRewriteResult,
    RewriteRequest,
    RewrittenQuery,
)
from patent_rag_vault.turn_rewriter.resolver import rewrite_dialogue_turn


class TurnRewriterService:
    """Stateless service enforcing single-query and batch query rewrite invariance."""

    def __init__(self, max_history_turns: int = 6, enable_ipc_expansion: bool = True) -> None:
        self.max_history_turns = max(0, int(max_history_turns))
        self.enable_ipc_expansion = bool(enable_ipc_expansion)

    def rewrite_single(self, request: RewriteRequest) -> RewrittenQuery:
        """Rewrite a single multi-turn examiner dialogue request."""
        return rewrite_dialogue_turn(
            request=request,
            max_history_turns=self.max_history_turns,
            enable_ipc_expansion=self.enable_ipc_expansion,
        )

    def rewrite_batch(self, requests: Sequence[RewriteRequest]) -> BatchRewriteResult:
        """Rewrite a batch of requests using identical isolated per-request execution."""
        outputs = tuple(self.rewrite_single(req) for req in requests)
        digest_input = "|".join(item.query_digest for item in outputs)
        batch_digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:24]
        return BatchRewriteResult(items=outputs, batch_digest=batch_digest)

    def verify_batch_invariance(self, requests: Sequence[RewriteRequest]) -> bool:
        """Verify element-by-element equality between single execution and batch execution."""
        singles = tuple(self.rewrite_single(req) for req in requests)
        batched = self.rewrite_batch(requests).items
        return singles == batched
