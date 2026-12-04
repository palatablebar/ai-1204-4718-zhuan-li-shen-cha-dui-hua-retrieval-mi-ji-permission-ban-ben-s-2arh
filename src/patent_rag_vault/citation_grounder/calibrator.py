"""Temperature-scaling calibration, ECE evaluation, offset verification, and OOD refusal."""

from __future__ import annotations

import math
import re
from typing import Mapping, Sequence

from patent_rag_vault.citation_grounder.contracts import (
    CalibrationPair,
    GroundedAnswer,
    GroundedCitation,
    GroundingPolicy,
    TemperatureCalibrationReport,
)
from patent_rag_vault.hybrid_locator.contracts import RetrievedChunkHit

QUERY_TERM_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u4e00-\u9fff]{2,}")

FOLD_CHARS = str.maketrans(
    {
        "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
        "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
        "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
        "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
        "％": "%", "（": "(", "）": ")", "，": ",", "；": ";",
        "：": ":", "＝": "=", "＋": "+", "－": "-", "＜": "<",
        "＞": ">", "～": "~", "／": "/", "μ": "u", "µ": "u",
    }
)


def stable_sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid avoiding overflow."""
    if logit >= 0.0:
        exp_neg = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(max(logit, -60.0))
    return exp_pos / (1.0 + exp_pos)


def compute_nll(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Compute binary negative log-likelihood safely with epsilon clamping."""
    if not probabilities or len(probabilities) != len(labels):
        return 0.0
    eps = 1e-12
    total = 0.0
    for prob, label in zip(probabilities, labels):
        p = max(eps, min(1.0 - eps, float(prob)))
        y = 1 if int(label) > 0 else 0
        total -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
    return total / len(probabilities)


def compute_ece(
    probabilities: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) with empty-bin 0/0 guard (TRAP-43, TRAP-44)."""
    n = len(probabilities)
    if n == 0 or n != len(labels) or num_bins <= 0:
        return 0.0
    bins_conf: list[list[float]] = [[] for _ in range(num_bins)]
    bins_acc: list[list[int]] = [[] for _ in range(num_bins)]

    for prob, label in zip(probabilities, labels):
        p = max(0.0, min(1.0, float(prob)))
        idx = min(num_bins - 1, int(p * num_bins))
        bins_conf[idx].append(p)
        bins_acc[idx].append(1 if int(label) > 0 else 0)

    ece = 0.0
    for confs, accs in zip(bins_conf, bins_acc):
        if not confs:
            continue
        avg_conf = sum(confs) / len(confs)
        avg_acc = sum(accs) / len(accs)
        ece += (len(confs) / n) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_scaling(
    pairs: Sequence[CalibrationPair],
    num_bins: int = 10,
) -> TemperatureCalibrationReport:
    """Fit scalar temperature T > 0 minimizing NLL on validation logit-label pairs (TRAP-44)."""
    if not pairs:
        return TemperatureCalibrationReport(
            fitted_temperature=1.0,
            raw_ece=0.0,
            calibrated_ece=0.0,
            raw_nll=0.0,
            calibrated_nll=0.0,
            sample_count=0,
            status_code="EMPTY_CALIBRATION_SET",
        )

    logits = [float(p.raw_logit) for p in pairs]
    labels = [1 if int(p.label) > 0 else 0 for p in pairs]
    raw_probs = [stable_sigmoid(z) for z in logits]
    raw_ece = compute_ece(raw_probs, labels, num_bins=num_bins)
    raw_nll = compute_nll(raw_probs, labels)

    # Coarse grid search followed by fine local refinement
    best_t = 1.0
    best_nll = raw_nll
    for step in range(25, 801, 5):
        candidate_t = step / 100.0
        probs = [stable_sigmoid(z / candidate_t) for z in logits]
        nll = compute_nll(probs, labels)
        if nll < best_nll - 1e-12:
            best_nll = nll
            best_t = candidate_t

    low = max(0.1, best_t - 0.1)
    high = best_t + 0.1
    for i in range(41):
        candidate_t = low + (high - low) * (i / 40.0)
        probs = [stable_sigmoid(z / candidate_t) for z in logits]
        nll = compute_nll(probs, labels)
        if nll < best_nll - 1e-12:
            best_nll = nll
            best_t = candidate_t

    cal_probs = [stable_sigmoid(z / best_t) for z in logits]
    cal_ece = compute_ece(cal_probs, labels, num_bins=num_bins)
    return TemperatureCalibrationReport(
        fitted_temperature=best_t,
        raw_ece=raw_ece,
        calibrated_ece=cal_ece,
        raw_nll=raw_nll,
        calibrated_nll=best_nll,
        sample_count=len(pairs),
        status_code="CALIBRATED",
    )


def _extract_salient_units(text: str) -> set[str]:
    folded = text.translate(FOLD_CHARS)
    out_chars = [
        chr(ord(ch) - 0xFEE0) if 0xFF01 <= ord(ch) <= 0xFF5E else ch
        for ch in folded
    ]
    clean = "".join(out_chars).lower()
    units: set[str] = set()
    for match in QUERY_TERM_RE.finditer(clean):
        token = match.group(0)
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            for idx in range(len(token) - 1):
                units.add(token[idx : idx + 2])
        elif len(token) >= 2:
            units.add(token)
    return units


def compute_evidence_support_logit(
    query_text: str,
    hits: Sequence[RetrievedChunkHit],
    context_limit: int = 0,
) -> tuple[float, float]:
    """Compute raw support logit and query salient term coverage from top evidence hits.

    TRAP-55: the evidence context no longer hard-truncates at the first three chunks.  The
    context window is configurable (``context_limit``; 0 = all returned hits), and for
    dependent-claim hits the exact-offset ancestor (parent/root independent claim) anchor
    texts are merged into the evidence units so term-hit verification connects to the core
    features of the depended-upon independent claim.  The child chunks themselves are never
    mutated or text-merged.
    """
    query_units = _extract_salient_units(query_text)
    if not hits or not query_units:
        return -4.0, 0.0

    limit = int(context_limit)
    context_hits = tuple(hits[:limit]) if limit > 0 else tuple(hits)

    evidence_parts: list[str] = [hit.verbatim_text for hit in context_hits]
    for hit in context_hits:
        for anchor in getattr(hit, "lineage_anchors", ()) or ():
            evidence_parts.append(anchor.excerpt)
    combined_evidence = " ".join(evidence_parts)
    evidence_units = _extract_salient_units(combined_evidence)
    overlap = query_units & evidence_units
    coverage = len(overlap) / len(query_units) if query_units else 0.0

    top_hit = hits[0]
    lexical_signal = math.log1p(max(0.0, top_hit.bm25_score))
    vector_signal = min(1.0, max(0.0, top_hit.vector_score))
    raw_logit = -2.2 + 4.8 * coverage + 1.15 * lexical_signal + 2.1 * vector_signal
    return raw_logit, coverage


def verify_citation_offset(
    citation: GroundedCitation,
    edition_raw_texts: Mapping[str, str],
) -> bool:
    """Verify that edition_raw_text[char_start:char_end] exactly matches citation.excerpt (TRAP-45)."""
    raw_text = edition_raw_texts.get(citation.edition_id)
    if raw_text is None:
        return False
    if citation.char_start < 0 or citation.char_end > len(raw_text) or citation.char_start >= citation.char_end:
        return False
    return raw_text[citation.char_start : citation.char_end] == citation.excerpt


def synthesize_grounded_answer(
    query_text: str,
    retrieval_status: str,
    hits: Sequence[RetrievedChunkHit],
    edition_raw_texts: Mapping[str, str],
    policy: GroundingPolicy,
) -> GroundedAnswer:
    """Calibrate evidence confidence, verify exact offsets, or emit explicit OOD refusal."""
    temperature = max(0.1, float(policy.temperature))

    if not hits:
        raw_conf = stable_sigmoid(-4.0)
        cal_conf = stable_sigmoid(-4.0 / temperature)
        refusal_reason = (
            f"检索前置阶段未返回可用授权有效证据（状态码：{retrieval_status}），按规拒答。"
        )
        return GroundedAnswer(
            answer_status="REFUSED_NO_ACCESSIBLE_EVIDENCE",
            answer_text=f"【拒答】{refusal_reason}",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature_used=temperature,
            term_coverage=0.0,
            citations=(),
            refusal_reason=refusal_reason,
            all_offsets_verified=True,
        )

    raw_logit, coverage = compute_evidence_support_logit(
        query_text,
        hits,
        context_limit=int(getattr(policy, "evidence_context_chunks", 6) or 0),
    )
    raw_conf = stable_sigmoid(raw_logit)
    cal_conf = stable_sigmoid(raw_logit / temperature)

    if cal_conf < policy.refusal_confidence_threshold or coverage < policy.min_term_coverage:
        refusal_reason = (
            f"校准后证据支撑置信度 {cal_conf:.3f}（阈值 {policy.refusal_confidence_threshold:.2f}）"
            f"或技术词覆盖度 {coverage:.3f}（阈值 {policy.min_term_coverage:.2f}）不足，判定为无依据或分布外问题并显式拒答。"
        )
        return GroundedAnswer(
            answer_status="REFUSED_UNGROUNDED",
            answer_text=f"【拒答】{refusal_reason}",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature_used=temperature,
            term_coverage=coverage,
            citations=(),
            refusal_reason=refusal_reason,
            all_offsets_verified=True,
        )

    max_citations = max(1, int(policy.max_citations))
    companion_cap = max(0, int(getattr(policy, "max_lineage_companions", 4) or 0))
    include_lineage = bool(getattr(policy, "include_lineage_ancestor_citations", True))

    citations: list[GroundedCitation] = []
    answer_lines: list[str] = []
    seen_citation_keys: set[tuple[str, str, int, int]] = set()
    lineage_links: list[dict[str, object]] = []
    primary_verified = 0

    def _append_citation(cit: GroundedCitation) -> bool:
        key = (cit.edition_id, cit.chunk_id, cit.char_start, cit.char_end)
        if key in seen_citation_keys:
            return False
        seen_citation_keys.add(key)
        citations.append(cit)
        answer_lines.append(f"{cit.citation_tag} {cit.excerpt}")
        return True

    # Phase 1: quota-bounded ranked primary citations (the tightened citation quota applies
    # here, exactly as before).
    for hit in hits[:max_citations]:
        raw_source = edition_raw_texts.get(hit.edition_id)
        if raw_source is None:
            continue
        if hit.char_start < 0 or hit.char_end > len(raw_source) or hit.char_start >= hit.char_end:
            continue
        exact_slice = raw_source[hit.char_start : hit.char_end]
        if exact_slice != hit.verbatim_text:
            continue

        primary_verified += 1
        tag = f"[{hit.doc_id}@{hit.edition_id}:{hit.char_start}-{hit.char_end}]"
        primary_cit = GroundedCitation(
            citation_tag=tag,
            doc_id=hit.doc_id,
            edition_id=hit.edition_id,
            chunk_id=hit.chunk_id,
            char_start=hit.char_start,
            char_end=hit.char_end,
            excerpt=exact_slice,
            offset_verified=True,
            support_score=hit.fused_score,
            claim_number=hit.claim_number,
            parent_claim_numbers=tuple(hit.parent_claim_numbers),
            root_claim_number=hit.root_claim_number,
            lineage_role="PRIMARY",
            companion_of_chunk_id="",
        )
        _append_citation(primary_cit)

        # Phase 2 (TRAP-55): lineage companions are MANDATORY provenance anchors attached to
        # a dependent primary hit.  They are resolved from the claim graph carried on the
        # hit (so context truncation of hits[:3] / a tightened max_citations cannot drop the
        # upstream parent independent claim), and every companion is re-verified against the
        # authoritative raw text with the same exact [start, end) offset contract.
        chain_records: list[dict[str, object]] = []
        if include_lineage and hit.claim_number is not None and hit.lineage_anchors:
            for anchor in tuple(hit.lineage_anchors)[:companion_cap]:
                if raw_source is None:
                    continue
                if (
                    anchor.char_start < 0
                    or anchor.char_end > len(raw_source)
                    or anchor.char_start >= anchor.char_end
                ):
                    continue
                anchor_slice = raw_source[anchor.char_start : anchor.char_end]
                if anchor_slice != anchor.excerpt:
                    continue
                anchor_tag = (
                    f"[{hit.doc_id}@{hit.edition_id}:{anchor.char_start}-{anchor.char_end}]"
                )
                companion_cit = GroundedCitation(
                    citation_tag=anchor_tag,
                    doc_id=hit.doc_id,
                    edition_id=hit.edition_id,
                    chunk_id=anchor.chunk_id,
                    char_start=anchor.char_start,
                    char_end=anchor.char_end,
                    excerpt=anchor_slice,
                    offset_verified=True,
                    support_score=hit.fused_score,
                    claim_number=anchor.claim_number,
                    parent_claim_numbers=(),
                    root_claim_number=hit.root_claim_number,
                    lineage_role=anchor.relation,
                    companion_of_chunk_id=hit.chunk_id,
                )
                # Emit the companion citation only if the anchor was not already selected as
                # a quota-bounded primary (dedup keeps the citation list stable).  The lineage
                # trace itself is always recorded so 主从溯源 is complete in the receipt.
                emitted_as_companion = _append_citation(companion_cit)
                chain_records.append(
                    {
                        "claim_number": anchor.claim_number,
                        "chunk_id": anchor.chunk_id,
                        "char_start": anchor.char_start,
                        "char_end": anchor.char_end,
                        "lineage_role": anchor.relation,
                        "citation_tag": anchor_tag,
                        "offset_verified": True,
                        "citation_emitted": emitted_as_companion,
                    }
                )

        if chain_records:
            lineage_links.append(
                {
                    "doc_id": hit.doc_id,
                    "edition_id": hit.edition_id,
                    "primary_chunk_id": hit.chunk_id,
                    "primary_claim_number": hit.claim_number,
                    "root_claim_number": hit.root_claim_number,
                    "ancestors": tuple(chain_records),
                }
            )

    if primary_verified == 0:
        refusal_reason = "候选证据片段未能通过原文字符级 Offset 对齐核验，拒绝输出未对齐答复。"
        return GroundedAnswer(
            answer_status="REFUSED_OFFSET_MISMATCH",
            answer_text=f"【拒答】{refusal_reason}",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature_used=temperature,
            term_coverage=coverage,
            citations=(),
            refusal_reason=refusal_reason,
            all_offsets_verified=False,
            lineage_links=(),
        )

    lineage_note = ""
    if lineage_links:
        chain_labels: list[str] = []
        for link in lineage_links:
            chain_numbers = [link.get("primary_claim_number")]
            chain_numbers.extend(item["claim_number"] for item in link["ancestors"])  # type: ignore[index]
            chain_labels.append("→".join(f"权利要求{num}" for num in chain_numbers if num is not None))
        lineage_note = (
            "\n主从权项溯源链（从属权项 → 直接父权 → 独立主权项，各锚点字符级 Offset 均核验通过）："
            + "；".join(chain_labels)
        )

    header = (
        f"依据授权且当前有效的专利修订条款（校准置信度 {cal_conf:.3f}，技术特征覆盖 {coverage:.2%}）："
    )
    answer_text = header + "\n" + "\n".join(answer_lines) + lineage_note
    return GroundedAnswer(
        answer_status="GROUNDED_ANSWER",
        answer_text=answer_text,
        raw_confidence=raw_conf,
        calibrated_confidence=cal_conf,
        temperature_used=temperature,
        term_coverage=coverage,
        citations=tuple(citations),
        refusal_reason="",
        all_offsets_verified=all(c.offset_verified for c in citations),
        lineage_links=tuple(lineage_links),
    )
