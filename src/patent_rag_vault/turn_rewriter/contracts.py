"""Public contracts for multi-turn examiner query rewriting with batch invariance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DialogueTurn:
    """Single historical dialogue turn between patent examiner and retrieval assistant."""

    role: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "text": self.text}


@dataclass(frozen=True)
class RewriteRequest:
    """Input payload for resolving anaphora and rewriting an examiner's current question."""

    session_id: str
    examiner_id: str
    current_query: str
    history: tuple[DialogueTurn, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if not self.examiner_id.strip():
            raise ValueError("examiner_id must not be empty")
        if self.current_query is None:
            raise ValueError("current_query must not be None")


@dataclass(frozen=True)
class AntecedentBinding:
    """Explicit binding between a pronoun/demonstrative mention and its antecedent entity."""

    mention: str
    resolved_entity: str
    source_turn_index: int
    entity_kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mention": self.mention,
            "resolved_entity": self.resolved_entity,
            "source_turn_index": self.source_turn_index,
            "entity_kind": self.entity_kind,
        }


@dataclass(frozen=True)
class RewrittenQuery:
    """Deterministic standalone query produced from a multi-turn examination dialogue."""

    session_id: str
    examiner_id: str
    original_query: str
    rewritten_query: str
    query_digest: str
    resolved_bindings: tuple[AntecedentBinding, ...] = field(default_factory=tuple)
    extracted_topics: tuple[str, ...] = field(default_factory=tuple)
    inferred_ipc_hints: tuple[str, ...] = field(default_factory=tuple)
    coreference_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "examiner_id": self.examiner_id,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "query_digest": self.query_digest,
            "resolved_bindings": [b.to_dict() for b in self.resolved_bindings],
            "extracted_topics": list(self.extracted_topics),
            "inferred_ipc_hints": list(self.inferred_ipc_hints),
            "coreference_applied": self.coreference_applied,
        }


@dataclass(frozen=True)
class BatchRewriteResult:
    """Batch query rewrite output with deterministic invariance signature."""

    items: tuple[RewrittenQuery, ...]
    batch_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.items),
            "batch_digest": self.batch_digest,
            "items": [item.to_dict() for item in self.items],
        }
