"""Pure, stateless anaphora resolver and topic rewriter guaranteeing batch invariance."""

from __future__ import annotations

import hashlib
import re

from patent_rag_vault.turn_rewriter.contracts import (
    AntecedentBinding,
    RewriteRequest,
    RewrittenQuery,
)

PATENT_NO_RE = re.compile(r"(?<![A-Za-z0-9])(?:CN|US|EP|JP|WO)\d{6,14}(?:\.\d|[A-Z]\d?)?(?![A-Za-z0-9])")
IPC_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-H]\d{2}[A-Z](?:\d{1,3}/\d{2,4})?(?![A-Za-z0-9])")
FORMULA_RE = re.compile(
    r"(?:α-)?(?:[A-Z][a-z]?(?:[₀-₉0-9]+(?:\.[₀-₉0-9]+)?|[⁺⁻⁰-⁹]+)?){2,}(?:·[A-Z][a-z]?[₀-₉0-9]*)*"
)
CLAIM_REF_RE = re.compile(r"(?:权利要求\s*\d+|具体实施例\s*\d+|实施例\s*\d+|Claim\s+\d+)")

DOMAIN_ENTITY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("高镍三元正极材料", "MATERIAL"),
    ("正极材料", "MATERIAL"),
    ("硫化物固态电解质", "MATERIAL"),
    ("固态电解质", "MATERIAL"),
    ("硅光FMCW激光雷达相干接收芯片", "DEVICE"),
    ("激光雷达相干接收芯片", "DEVICE"),
    ("激光雷达芯片", "DEVICE"),
    ("混合键合三维堆叠结构", "DEVICE"),
    ("混合键合结构", "DEVICE"),
    ("双层梯度包覆结构", "STRUCTURE"),
    ("马赫-曾德尔干涉仪", "STRUCTURE"),
    ("双频莫尔条纹对准标记", "STRUCTURE"),
)

TOPIC_TO_IPC: dict[str, str] = {
    "正极材料": "H01M",
    "LiNi": "H01M",
    "固态电解质": "H01M",
    "硫化物": "H01M",
    "激光雷达": "G01S",
    "FMCW": "G01S",
    "MZI": "G01S",
    "混合键合": "H01L",
    "晶圆": "H01L",
    "SiO": "H01L",
}

COREF_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"该正极材料|上述正极材料|该材料|上述材料"), ("FORMULA", "MATERIAL")),
    (re.compile(r"上述电解质|该电解质"), ("FORMULA", "MATERIAL")),
    (re.compile(r"该激光雷达芯片|上述芯片|该芯片|所述芯片"), ("DEVICE", "STRUCTURE")),
    (re.compile(r"该技术方案|上述技术方案|该方案|所述方案"), ("DEVICE", "MATERIAL", "PATENT_NO")),
    (re.compile(r"上述权利要求|该权利要求|所述权利要求|this claim|the aforesaid claim", re.I), ("CLAIM", "PATENT_NO")),
    (re.compile(r"该专利|上述专利|所述专利|the patent", re.I), ("PATENT_NO", "MATERIAL", "DEVICE")),
    (re.compile(r"所述结构|该结构|上述结构"), ("STRUCTURE", "DEVICE")),
    (re.compile(r"其制备工艺|其参数|其性能|前者"), ("FORMULA", "MATERIAL", "DEVICE")),
)


def extract_turn_entities(text: str, turn_index: int) -> list[tuple[str, str, int]]:
    """Extract deterministic (entity_kind, entity_text, turn_index) tuples from one turn."""
    found: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()

    for match in PATENT_NO_RE.finditer(text):
        val = match.group(0)
        if ("PATENT_NO", val) not in seen:
            seen.add(("PATENT_NO", val))
            found.append(("PATENT_NO", val, turn_index))

    for match in FORMULA_RE.finditer(text):
        val = match.group(0)
        if len(val) >= 3 and any(ch.isdigit() or "\u2080" <= ch <= "\u2089" for ch in val):
            if not PATENT_NO_RE.fullmatch(val) and not IPC_CODE_RE.fullmatch(val):
                if ("FORMULA", val) not in seen:
                    seen.add(("FORMULA", val))
                    found.append(("FORMULA", val, turn_index))

    for phrase, kind in DOMAIN_ENTITY_PATTERNS:
        if phrase in text and (kind, phrase) not in seen:
            seen.add((kind, phrase))
            found.append((kind, phrase, turn_index))

    for match in CLAIM_REF_RE.finditer(text):
        val = re.sub(r"\s+", "", match.group(0))
        if ("CLAIM", val) not in seen:
            seen.add(("CLAIM", val))
            found.append(("CLAIM", val, turn_index))

    for match in IPC_CODE_RE.finditer(text):
        val = match.group(0)
        if ("IPC", val) not in seen:
            seen.add(("IPC", val))
            found.append(("IPC", val, turn_index))

    return found


def infer_ipc_hints(text: str) -> tuple[str, ...]:
    """Infer deterministic IPC prefix hints purely from the text itself."""
    hints: set[str] = set()
    for match in IPC_CODE_RE.finditer(text):
        hints.add(match.group(0)[:4])
    for keyword, ipc_prefix in TOPIC_TO_IPC.items():
        if keyword in text:
            hints.add(ipc_prefix)
    return tuple(sorted(hints))


def _select_antecedent(
    history_entities: list[tuple[str, str, int]],
    preferred_kinds: tuple[str, ...],
) -> tuple[str, str, int] | None:
    """Select the most recent antecedent matching preferred entity kinds deterministically."""
    for kind in preferred_kinds:
        matching = [item for item in history_entities if item[0] == kind]
        if matching:
            matching.sort(key=lambda item: (-item[2], -len(item[1]), item[1]))
            return matching[0]
    if history_entities:
        fallback = sorted(history_entities, key=lambda item: (-item[2], -len(item[1]), item[1]))
        return fallback[0]
    return None


def rewrite_dialogue_turn(
    request: RewriteRequest,
    max_history_turns: int = 6,
    enable_ipc_expansion: bool = True,
) -> RewrittenQuery:
    """Resolve coreferences and produce a standalone canonical query without external state.

    Every decision depends exclusively on `request` and immutable parameters, ensuring
    strict Batch Invariance (TRAP-53) between single-request and batched execution.
    """
    request.validate()
    original = request.current_query.strip()
    recent_history = request.history[-max(0, int(max_history_turns)):] if max_history_turns > 0 else ()

    history_entities: list[tuple[str, str, int]] = []
    for idx, turn in enumerate(recent_history):
        history_entities.extend(extract_turn_entities(turn.text, idx))

    rewritten = original
    bindings: list[AntecedentBinding] = []
    used_mentions: set[str] = set()

    for pattern, preferred_kinds in COREF_PATTERNS:
        match = pattern.search(rewritten)
        if not match:
            continue
        mention = match.group(0)
        if mention in used_mentions:
            continue
        antecedent = _select_antecedent(history_entities, preferred_kinds)
        if antecedent is None:
            continue
        ent_kind, ent_text, src_turn = antecedent
        if ent_text not in rewritten:
            rewritten = rewritten[:match.start()] + ent_text + rewritten[match.end():]
        bindings.append(
            AntecedentBinding(
                mention=mention,
                resolved_entity=ent_text,
                source_turn_index=src_turn,
                entity_kind=ent_kind,
            )
        )
        used_mentions.add(mention)

    # Carry forward patent number anchor if dialogue established one and query omitted it.
    patent_anchors = [item for item in history_entities if item[0] == "PATENT_NO"]
    if patent_anchors and bindings:
        patent_anchors.sort(key=lambda item: (-item[2], item[1]))
        anchor_no = patent_anchors[0][1]
        if anchor_no not in rewritten:
            rewritten = f"{anchor_no} {rewritten}"

    current_entities = extract_turn_entities(rewritten, len(recent_history))
    topic_set = sorted({ent_text for _, ent_text, _ in current_entities})
    ipc_hints = infer_ipc_hints(rewritten) if enable_ipc_expansion else ()

    canonical_digest_src = f"{request.examiner_id}::{rewritten}::{'|'.join(ipc_hints)}"
    query_digest = hashlib.sha256(canonical_digest_src.encode("utf-8")).hexdigest()[:24]

    return RewrittenQuery(
        session_id=request.session_id,
        examiner_id=request.examiner_id,
        original_query=original,
        rewritten_query=rewritten,
        query_digest=query_digest,
        resolved_bindings=tuple(bindings),
        extracted_topics=tuple(topic_set),
        inferred_ipc_hints=ipc_hints,
        coreference_applied=bool(bindings),
    )
