"""Patent edition effective-window overlap, optimistic locking, and invalidation module."""

from __future__ import annotations

from patent_rag_vault.version_invalidator.contracts import (
    ActiveEditionSnapshot,
    BlockedEditionRecord,
    EditionMutationResult,
    EditionOptimisticLockError,
    EffectiveWindow,
    PatentEditionRecord,
    WindowOverlapConflict,
)
from patent_rag_vault.version_invalidator.service import VersionInvalidatorService

__all__ = [
    "ActiveEditionSnapshot",
    "BlockedEditionRecord",
    "EditionMutationResult",
    "EditionOptimisticLockError",
    "EffectiveWindow",
    "PatentEditionRecord",
    "VersionInvalidatorService",
    "WindowOverlapConflict",
]
