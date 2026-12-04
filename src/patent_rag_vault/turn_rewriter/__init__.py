"""Multi-turn patent examination anaphora resolution and query rewriting module."""

from __future__ import annotations

from patent_rag_vault.turn_rewriter.contracts import (
    AntecedentBinding,
    BatchRewriteResult,
    DialogueTurn,
    RewriteRequest,
    RewrittenQuery,
)
from patent_rag_vault.turn_rewriter.service import TurnRewriterService

__all__ = [
    "AntecedentBinding",
    "BatchRewriteResult",
    "DialogueTurn",
    "RewriteRequest",
    "RewrittenQuery",
    "TurnRewriterService",
]
