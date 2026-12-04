"""Claim dependency lineage graph for Chinese/English patent claims (TRAP-55).

Dependent claims (从属权项) express their technical features through references such as
``根据权利要求1所述的...`` / ``根据权利要求1或2所述...`` / ``权利要求1至3任一项`` /
``according to claim 2``.  Scoring every claim chunk in isolation loses the upstream
independent claim (上游主权项), and citation windows truncated to the first three chunks
then drop the parent entirely.

This module only builds the deterministic 主从关系 graph and exact-offset anchors; it never
rewrites or normalizes the authoritative raw text (TRAP-45 offsets stay intact).  The
retrieval bridge and lineage-aware citation assembly live in ``hybrid_locator`` /
``citation_grounder`` and consume the anchors produced here.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Sequence

from patent_rag_vault.clause_chunker.contracts import (
    ClaimLineageAnchor,
    ClaimLineageMap,
    ClaimLineageNode,
    ClauseChunk,
)

# Fullwidth digits are accepted in claim numbers as well as quantities; the conversion is
# applied ONLY to extracted numbers, never to raw-text offsets.
FULLWIDTH_DIGIT_TRANS = str.maketrans("０１２３４５６７８９", "0123456789")

_CLAIM_LABEL_NUM_RE = re.compile(
    r"权利要求\s*([0-9０-９]+)|Claim\s+([0-9０-９]+)", re.IGNORECASE
)

# A dependency reference cluster: an optional dependency verb followed by one claim mention
# and a connector-enumerated/ranged list, e.g. "根据权利要求1、2或3" / "claim 1-3".
_REF_CLUSTER_RE = re.compile(
    r"(?:根据|如|按照|依照|依据|参见|参考|详见|见|"
    r"according\s+to|as\s+(?:defined|set\s+forth|described)\s+in|"
    r"see\s+also)\s*"
    r"(?:权利要求|Claims?)\s*"
    r"([0-9０-９]+"
    r"(?:\s*(?:[、,，]|或|和|与|及|至|到|[-–—~～])\s*[0-9０-９]+)*)"
    r"(?:\s*(?:中|之)?\s*任[一何]?[项条])?",
    re.IGNORECASE,
)

_BARE_CLAIM_MENTION_RE = re.compile(r"(?:权利要求|Claims?)\s*([0-9０-９]+)", re.IGNORECASE)

_RANGE_CONNECTORS = ("至", "到", "-", "–", "—", "~", "～")
_MAX_RANGE_EXPANSION = 200


def normalize_claim_number(token: str) -> int:
    """Convert an ASCII/fullwidth digit token to an integer claim number."""
    return int(token.translate(FULLWIDTH_DIGIT_TRANS))


def claim_number_from_label(label: str) -> int | None:
    """Extract the leading claim number from a structural section label (e.g. '权利要求2')."""
    if not label:
        return None
    match = _CLAIM_LABEL_NUM_RE.search(label)
    if match is None:
        return None
    raw_num = match.group(1) or match.group(2)
    return normalize_claim_number(raw_num)


def _parse_reference_cluster(cluster: str) -> tuple[int, ...]:
    """Expand a reference cluster into claim numbers, expanding explicit ranges."""
    digit_matches = list(re.finditer(r"[0-9０-９]+", cluster))
    if not digit_matches:
        return ()
    numbers: list[int] = []

    def add(value: int) -> None:
        if 0 < value <= _MAX_RANGE_EXPANSION and value not in numbers:
            numbers.append(value)

    for idx, match in enumerate(digit_matches):
        current = normalize_claim_number(match.group(0))
        if idx + 1 < len(digit_matches):
            gap = cluster[match.end() : digit_matches[idx + 1].start()]
            if any(connector in gap for connector in _RANGE_CONNECTORS):
                following = normalize_claim_number(digit_matches[idx + 1].group(0))
                low, high = sorted((current, following))
                if 0 < low <= high <= _MAX_RANGE_EXPANSION:
                    for value in range(low, high + 1):
                        add(value)
                    continue
        add(current)
    return tuple(numbers)


def extract_parent_claim_numbers(section_text: str, self_claim_number: int) -> tuple[int, ...]:
    """Extract deterministic direct-parent claim numbers from one claim section text.

    Supports ``根据权利要求N所述``, enumerated parents (``1、2或3``), ranges (``1至3`` /
    ``1-3``), and English ``according to claims 1, 2``.  The claim's own header number is
    excluded.  Order is the order of first appearance in the text (deterministic).
    """
    parents: list[int] = []

    def add(number: int) -> None:
        if number != self_claim_number and number not in parents:
            parents.append(number)

    for cluster_match in _REF_CLUSTER_RE.finditer(section_text):
        for number in _parse_reference_cluster(cluster_match.group(1)):
            add(number)

    # Bare mentions catch dependency phrasings without a recognized lead verb and any
    # reference the cluster regex did not enumerate.
    for mention in _BARE_CLAIM_MENTION_RE.finditer(section_text):
        add(normalize_claim_number(mention.group(1)))

    return tuple(parents)


def build_claim_lineage_map(
    edition_id: str,
    raw_text: str,
    sections: Sequence[tuple[str, str, int, int]],
) -> ClaimLineageMap:
    """Build the claim dependency graph from located structural sections of one edition."""
    raw_nodes: dict[int, ClaimLineageNode] = {}

    for kind, label, sec_start, sec_end in sections:
        if kind != "CLAIM":
            continue
        self_number = claim_number_from_label(label)
        if self_number is None:
            header_match = _BARE_CLAIM_MENTION_RE.search(raw_text[sec_start:sec_end])
            if header_match is None:
                continue
            self_number = normalize_claim_number(header_match.group(1))
        section_text = raw_text[sec_start:sec_end]
        parents = extract_parent_claim_numbers(section_text, self_number)
        raw_nodes[self_number] = ClaimLineageNode(
            claim_number=self_number,
            section_label=label,
            char_start=sec_start,
            char_end=sec_end,
            is_independent=len(parents) == 0,
            parent_claim_numbers=parents,
        )

    resolved: dict[int, ClaimLineageNode] = {}
    for claim_number in sorted(raw_nodes):
        node = raw_nodes[claim_number]
        # BFS over the parent edges: direct parents first, then grandparents, deduplicated.
        ancestors: list[int] = []
        visited = {claim_number}
        frontier: list[int] = list(node.parent_claim_numbers)
        while frontier:
            next_frontier: list[int] = []
            for parent_number in frontier:
                if parent_number in visited:
                    continue
                visited.add(parent_number)
                ancestors.append(parent_number)
                parent_node = raw_nodes.get(parent_number)
                if parent_node is not None:
                    next_frontier.extend(parent_node.parent_claim_numbers)
            frontier = next_frontier

        root_number: int | None = None
        for ancestor_number in reversed(ancestors):
            ancestor_node = raw_nodes.get(ancestor_number)
            if ancestor_node is not None and not ancestor_node.parent_claim_numbers:
                root_number = ancestor_number
                break
        if root_number is None:
            independent_self = [
                n for n in ancestors if raw_nodes.get(n) is not None and raw_nodes[n].is_independent
            ]
            if independent_self:
                root_number = independent_self[-1]

        resolved[claim_number] = dataclasses.replace(
            node,
            root_claim_number=root_number,
            lineage_depth=len(ancestors),
            ancestor_claim_numbers=tuple(ancestors),
        )

    return ClaimLineageMap(
        edition_id=edition_id,
        nodes=tuple(resolved.values()),
    )


def enrich_chunks_with_lineage(
    chunks: Sequence[ClauseChunk],
    lineage: ClaimLineageMap,
) -> tuple[ClauseChunk, ...]:
    """Attach scalar lineage fields and exact-offset ancestor anchors to claim chunks.

    The child chunk's own ``verbatim_text`` / ``normalized_search_text`` are NEVER modified:
    parent claim text is only referenced through separate ``ClaimLineageAnchor`` objects,
    avoiding the recall/precision dilution of merging parent full text into the child block.
    """
    first_chunk_by_claim: dict[int, ClauseChunk] = {}
    for chunk in sorted(chunks, key=lambda item: (item.chunk_index, item.chunk_id)):
        if (
            chunk.section_kind == "CLAIM"
            and chunk.claim_number is not None
            and chunk.claim_number not in first_chunk_by_claim
        ):
            first_chunk_by_claim[chunk.claim_number] = chunk

    enriched: list[ClauseChunk] = []
    for chunk in chunks:
        if chunk.section_kind != "CLAIM" or chunk.claim_number is None:
            enriched.append(chunk)
            continue
        node = lineage.node(chunk.claim_number)
        if node is None:
            enriched.append(chunk)
            continue

        anchors: list[ClaimLineageAnchor] = []
        for ancestor_number in node.ancestor_claim_numbers:
            ancestor_chunk = first_chunk_by_claim.get(ancestor_number)
            if ancestor_chunk is None:
                continue
            ancestor_node = lineage.node(ancestor_number)
            if ancestor_number in node.parent_claim_numbers:
                relation = "DIRECT_PARENT"
            elif ancestor_node is not None and ancestor_node.is_independent:
                relation = "ROOT_INDEPENDENT"
            else:
                relation = "ANCESTOR_CHAIN"
            anchors.append(
                ClaimLineageAnchor(
                    claim_number=ancestor_number,
                    chunk_id=ancestor_chunk.chunk_id,
                    char_start=ancestor_chunk.char_start,
                    char_end=ancestor_chunk.char_end,
                    excerpt=ancestor_chunk.verbatim_text,
                    relation=relation,
                )
            )

        enriched.append(
            dataclasses.replace(
                chunk,
                parent_claim_numbers=node.parent_claim_numbers,
                root_claim_number=node.root_claim_number,
                claim_lineage_depth=node.lineage_depth,
                lineage_anchors=tuple(anchors),
            )
        )
    return tuple(enriched)
