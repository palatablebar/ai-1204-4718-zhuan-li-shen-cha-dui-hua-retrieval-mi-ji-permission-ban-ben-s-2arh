"""Offset-exact patent clause parser resilient to fullwidth symbols and chemical formulas."""

from __future__ import annotations

import re
from typing import Iterable

from patent_rag_vault.clause_chunker.contracts import (
    ClauseChunk,
    ClauseDocumentInput,
    OffsetVerificationResult,
    SentenceSpan,
)
from patent_rag_vault.clause_chunker.claim_lineage import (
    build_claim_lineage_map,
    claim_number_from_label,
    enrich_chunks_with_lineage,
)

SECTION_HEADER_RE = re.compile(
    r"(?m)^(?:【(?P<bracket>[^】]{1,24})】|(?P<cn_claim>权利要求\s*\d+\s*[：:])|"
    r"(?P<en_claim>Claim\s+\d+\s*[.:])|\[(?P<para>\d{4})\])"
)

SENTENCE_BOUNDARY_RE = re.compile(r"[。；;\n]+|(?<!\d)\.(?!\d)")

SUBSCRIPT_MAP = str.maketrans(
    {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁺": "+",
        "⁻": "-",
        "％": "%",
        "（": "(",
        "）": ")",
        "，": ",",
        "；": ";",
        "：": ":",
        "＝": "=",
        "＋": "+",
        "－": "-",
        "＜": "<",
        "＞": ">",
        "～": "~",
        "／": "/",
        "　": " ",
        "μ": "u",
        "µ": "u",
    }
)


def fold_for_indexing(text: str) -> str:
    """Fold fullwidth digits/letters and chemical subscripts ONLY for search indexing.

    Never apply this transformation to source text before computing [char_start, char_end)
    slices, because fullwidth/Unicode normalization changes codepoint lengths and causes
    offset drift on mixed CJK/chemical patent clauses (TRAP-45).
    """
    out_chars: list[str] = []
    translated = text.translate(SUBSCRIPT_MAP)
    for ch in translated:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            out_chars.append(chr(code - 0xFEE0))
        elif ch == "℃":
            out_chars.append("c")
        else:
            out_chars.append(ch)
    collapsed = re.sub(r"\s+", " ", "".join(out_chars)).strip().lower()
    return collapsed


def classify_section_kind(label: str) -> str:
    """Classify a patent structural heading into a canonical section kind."""
    compact = label.strip().lower()
    if "权利要求" in compact or compact.startswith("claim"):
        return "CLAIM"
    if "实施例" in compact or "example" in compact:
        return "EMBODIMENT"
    if "发明内容" in compact or "summary" in compact:
        return "SUMMARY"
    if "背景技术" in compact or "background" in compact:
        return "BACKGROUND"
    if "技术领域" in compact or "field" in compact:
        return "TECH_FIELD"
    if compact.isdigit():
        return "PARAGRAPH"
    return "SPECIFICATION"


def locate_structural_sections(raw_text: str) -> list[tuple[str, str, int, int]]:
    """Locate (section_kind, section_label, start_idx, end_idx) directly on raw_text."""
    if not raw_text:
        return []
    matches = list(SECTION_HEADER_RE.finditer(raw_text))
    if not matches:
        stripped_start = len(raw_text) - len(raw_text.lstrip())
        stripped_end = len(raw_text.rstrip())
        if stripped_start >= stripped_end:
            return []
        return [("SPECIFICATION", "全文", stripped_start, stripped_end)]

    sections: list[tuple[str, str, int, int]] = []
    first_start = matches[0].start()
    if raw_text[:first_start].strip():
        pre_start = len(raw_text[:first_start]) - len(raw_text[:first_start].lstrip())
        pre_end = len(raw_text[:first_start].rstrip())
        if pre_start < pre_end:
            sections.append(("PREAMBLE", "前言", pre_start, pre_end))

    for idx, match in enumerate(matches):
        sec_start = match.start()
        sec_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        while sec_end > sec_start and raw_text[sec_end - 1].isspace():
            sec_end -= 1
        label = (
            match.group("bracket")
            or match.group("cn_claim")
            or match.group("en_claim")
            or match.group("para")
            or "条款"
        ).strip("：:. ")
        kind = classify_section_kind(label)
        if sec_start < sec_end:
            sections.append((kind, label, sec_start, sec_end))
    return sections


def split_section_sentences(raw_text: str, sec_start: int, sec_end: int) -> list[SentenceSpan]:
    """Split a section into exact-offset SentenceSpan items referencing raw_text."""
    spans: list[SentenceSpan] = []
    cursor = sec_start
    sent_idx = 0

    def emit_span(s_start: int, s_end: int) -> None:
        nonlocal sent_idx
        while s_start < s_end and raw_text[s_start].isspace():
            s_start += 1
        while s_end > s_start and raw_text[s_end - 1].isspace():
            s_end -= 1
        if s_start < s_end:
            spans.append(
                SentenceSpan(
                    sentence_index=sent_idx,
                    char_start=s_start,
                    char_end=s_end,
                    verbatim_text=raw_text[s_start:s_end],
                )
            )
            sent_idx += 1

    for match in SENTENCE_BOUNDARY_RE.finditer(raw_text, sec_start, sec_end):
        boundary_end = match.end()
        if raw_text[match.start():boundary_end].strip() == "":
            emit_span(cursor, match.start())
        else:
            emit_span(cursor, boundary_end)
        cursor = boundary_end

    if cursor < sec_end:
        emit_span(cursor, sec_end)

    if not spans and sec_start < sec_end:
        emit_span(sec_start, sec_end)
    return spans


def chunk_patent_document(
    doc: ClauseDocumentInput,
    max_chunk_chars: int = 260,
    overlap_sentences: int = 1,
) -> tuple[ClauseChunk, ...]:
    """Chunk a patent edition into structural chunks with exact raw_text character offsets."""
    doc.validate()
    max_chars = max(60, int(max_chunk_chars))
    overlap = max(0, int(overlap_sentences))
    raw_text = doc.raw_text
    sections = locate_structural_sections(raw_text)
    chunks: list[ClauseChunk] = []
    chunk_counter = 0

    for sec_kind, sec_label, sec_start, sec_end in sections:
        sentences = split_section_sentences(raw_text, sec_start, sec_end)
        if not sentences:
            continue

        section_claim_number = (
            claim_number_from_label(sec_label) if sec_kind == "CLAIM" else None
        )

        idx = 0
        while idx < len(sentences):
            window: list[SentenceSpan] = [sentences[idx]]
            cursor = idx + 1
            while cursor < len(sentences):
                prospective_end = sentences[cursor].char_end
                prospective_len = prospective_end - window[0].char_start
                if prospective_len > max_chars:
                    break
                window.append(sentences[cursor])
                cursor += 1

            c_start = window[0].char_start
            c_end = window[-1].char_end
            verbatim = raw_text[c_start:c_end]
            chunk_id = f"{doc.edition_id}::C{chunk_counter:03d}"
            chunks.append(
                ClauseChunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    edition_id=doc.edition_id,
                    section_kind=sec_kind,
                    section_label=sec_label,
                    chunk_index=chunk_counter,
                    char_start=c_start,
                    char_end=c_end,
                    verbatim_text=verbatim,
                    normalized_search_text=fold_for_indexing(verbatim),
                    ipc_class=doc.ipc_class,
                    security_level=doc.security_level,
                    department_code=doc.department_code,
                    sentence_spans=tuple(window),
                    claim_number=section_claim_number,
                )
            )
            chunk_counter += 1

            if cursor >= len(sentences):
                break
            next_idx = max(idx + 1, cursor - overlap)
            idx = next_idx

    # TRAP-55: resolve 主从权项 dependency graph and attach exact-offset ancestor anchors.
    # Child chunk text stays pristine; parent features are linked, not merged into the block.
    lineage_map = build_claim_lineage_map(doc.edition_id, raw_text, sections)
    return enrich_chunks_with_lineage(chunks, lineage_map)


def verify_chunk_offsets(
    edition_id: str,
    raw_text: str,
    chunks: Iterable[ClauseChunk],
) -> OffsetVerificationResult:
    """Audit every chunk and sentence span against raw_text[start:end] for zero drift."""
    chunk_list = list(chunks)
    mismatches: list[str] = []
    verified_chunks = 0
    verified_sentences = 0

    for chunk in chunk_list:
        if chunk.char_start < 0 or chunk.char_end > len(raw_text) or chunk.char_start >= chunk.char_end:
            mismatches.append(f"{chunk.chunk_id}: invalid bounds [{chunk.char_start}, {chunk.char_end})")
            continue
        actual_slice = raw_text[chunk.char_start:chunk.char_end]
        if actual_slice != chunk.verbatim_text:
            mismatches.append(f"{chunk.chunk_id}: chunk text mismatch at [{chunk.char_start}, {chunk.char_end})")
        else:
            verified_chunks += 1

        for span in chunk.sentence_spans:
            if span.char_start < chunk.char_start or span.char_end > chunk.char_end:
                mismatches.append(f"{chunk.chunk_id}#S{span.sentence_index}: span outside chunk")
                continue
            actual_sent = raw_text[span.char_start:span.char_end]
            if actual_sent != span.verbatim_text:
                mismatches.append(f"{chunk.chunk_id}#S{span.sentence_index}: sentence slice mismatch")
            else:
                verified_sentences += 1

    return OffsetVerificationResult(
        edition_id=edition_id,
        total_chunks=len(chunk_list),
        verified_chunks=verified_chunks,
        verified_sentences=verified_sentences,
        mismatches=tuple(mismatches),
    )
