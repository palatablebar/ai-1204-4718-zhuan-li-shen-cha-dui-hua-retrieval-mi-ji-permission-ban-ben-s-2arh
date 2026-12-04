"""BM25 + sparse feature vector scorer with scale-invariant RRF/quantile fusion."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from patent_rag_vault.clause_chunker.contracts import ClauseChunk
from patent_rag_vault.hybrid_locator.contracts import (
    HybridSearchConfig,
    RetrievalMetrics,
    RetrievedChunkHit,
)

FOLD_TABLE = str.maketrans(
    {
        "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
        "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
        "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
        "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
        "⁺": "+", "⁻": "-", "％": "%", "（": "(", "）": ")",
        "，": ",", "；": ";", "：": ":", "＝": "=", "＋": "+",
        "－": "-", "＜": "<", "＞": ">", "～": "~", "／": "/",
        "　": " ", "μ": "u", "µ": "u",
    }
)

ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

STOP_TOKENS = frozenset(
    {
        "的", "了", "在", "是", "和", "与", "为", "及", "对", "中", "于", "一种",
        "所述", "根据", "包括", "具有", "特征", "具体", "多少", "什么", "请问", "查询",
        "核查", "检索", "提供", "关于", "以及", "可以", "实现", "通过", "进行", "采用",
    }
)


def fold_search_string(text: str) -> str:
    """Normalize fullwidth characters and chemical subscripts for retrieval matching."""
    translated = text.translate(FOLD_TABLE)
    chars: list[str] = []
    for ch in translated:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            chars.append(chr(code - 0xFEE0))
        elif ch == "℃":
            chars.append("c")
        else:
            chars.append(ch)
    return "".join(chars).lower()


def tokenize_patent_text(text: str) -> list[str]:
    """Extract mixed CJK bigram/unigram and alphanumeric/chemical tokens."""
    folded = fold_search_string(text)
    tokens: list[str] = []

    for match in ASCII_TOKEN_RE.finditer(folded):
        tok = match.group(0).strip("._/-")
        if len(tok) >= 2:
            tokens.append(tok)
            if any(sep in tok for sep in ("-", "/", ".")):
                for sub in re.split(r"[-/.]+", tok):
                    if len(sub) >= 2:
                        tokens.append(sub)

    for match in CJK_RUN_RE.finditer(folded):
        run = match.group(0)
        if len(run) == 1:
            if run not in STOP_TOKENS:
                tokens.append(run)
            continue
        for idx in range(len(run) - 1):
            bg = run[idx : idx + 2]
            if bg not in STOP_TOKENS:
                tokens.append(bg)
        if len(run) <= 4 and run not in STOP_TOKENS:
            tokens.append(run)

    return tokens


def build_sparse_feature_vector(
    tokens: Sequence[str],
    idf_map: dict[str, float],
    ipc_prefixes: Sequence[str] = (),
) -> dict[str, float]:
    """Build an L2-normalized sparse technical feature vector (TF-IDF + IPC features)."""
    counts = Counter(tokens)
    raw: dict[str, float] = {}
    for tok, freq in counts.items():
        tf_weight = 1.0 + math.log(freq)
        raw[f"t:{tok}"] = tf_weight * idf_map.get(tok, 1.0)
    for prefix in ipc_prefixes:
        clean = prefix.strip().lower()[:4]
        if clean:
            raw[f"ipc:{clean}"] = 1.8

    norm = math.sqrt(sum(val * val for val in raw.values()))
    if norm <= 0.0:
        return {}
    return {key: val / norm for key, val in raw.items()}


def sparse_cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute exact cosine similarity between two L2-normalized sparse vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
    return max(0.0, min(1.0, dot))


def score_and_fuse_chunks(
    query_text: str,
    chunks: Sequence[ClauseChunk],
    config: HybridSearchConfig,
    ipc_hints: Sequence[str] = (),
) -> tuple[str, tuple[RetrievedChunkHit, ...]]:
    """Run dual-path BM25 + sparse vector retrieval with scale-invariant RRF/quantile fusion.

    Enforces:
    - TRAP-43: empty corpus or zero lexical/vector hits return explicit status codes safely.
    - TRAP-50: RRF + rank-quantile fusion is strictly invariant to linear rescaling of
      either BM25 or cosine similarity scores.
    - TRAP-53: pure per-query scoring with deterministic tie-breaking guarantees batch invariance.
    """
    if not chunks:
        return "EMPTY_CANDIDATE_CORPUS", ()

    query_tokens = tokenize_patent_text(query_text)
    if not query_tokens:
        return "EMPTY_QUERY_TOKENS", ()

    ordered_chunks = sorted(chunks, key=lambda item: (item.doc_id, item.edition_id, item.chunk_id))
    doc_tokens_list = [tokenize_patent_text(chunk.normalized_search_text) for chunk in ordered_chunks]
    num_docs = len(ordered_chunks)
    total_len = sum(len(toks) for toks in doc_tokens_list)
    avg_dl = (total_len / num_docs) if num_docs > 0 and total_len > 0 else 1.0

    df_counter: Counter[str] = Counter()
    for toks in doc_tokens_list:
        for unique_tok in set(toks):
            df_counter[unique_tok] += 1

    idf_map: dict[str, float] = {}
    for tok, df in df_counter.items():
        idf_map[tok] = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))

    query_tf = Counter(query_tokens)
    query_vec = build_sparse_feature_vector(query_tokens, idf_map, ipc_prefixes=ipc_hints)

    raw_records: list[dict[str, object]] = []
    lex_scale = max(1e-9, float(config.lexical_scale_multiplier))
    vec_scale = max(1e-9, float(config.vector_scale_multiplier))

    for chunk, doc_toks in zip(ordered_chunks, doc_tokens_list):
        tf_doc = Counter(doc_toks)
        dl = len(doc_toks)
        bm25 = 0.0
        matched: list[str] = []
        for q_tok in sorted(query_tf):
            freq = tf_doc.get(q_tok, 0)
            if freq <= 0:
                continue
            matched.append(q_tok)
            idf = idf_map.get(q_tok, 0.0)
            denom = freq + config.bm25_k1 * (1.0 - config.bm25_b + config.bm25_b * (dl / avg_dl))
            bm25 += idf * (freq * (config.bm25_k1 + 1.0)) / max(denom, 1e-12)

        doc_vec = build_sparse_feature_vector(doc_toks, idf_map, ipc_prefixes=(chunk.ipc_class[:4],))
        cos_sim = sparse_cosine(query_vec, doc_vec)

        if bm25 <= 0.0 and not matched:
            continue

        raw_records.append(
            {
                "chunk": chunk,
                "bm25": bm25 * lex_scale,
                "vector": cos_sim * vec_scale,
                "matched": tuple(matched),
            }
        )

    if not raw_records:
        return "NO_MATCHING_CHUNKS", ()

    n_matched = len(raw_records)
    # Deterministic per-path rankings (invariant to positive linear scale multipliers)
    lex_order = sorted(
        range(n_matched),
        key=lambda i: (-float(raw_records[i]["bm25"]), raw_records[i]["chunk"].chunk_id),  # type: ignore[union-attr]
    )
    vec_order = sorted(
        range(n_matched),
        key=lambda i: (-float(raw_records[i]["vector"]), raw_records[i]["chunk"].chunk_id),  # type: ignore[union-attr]
    )

    lex_rank = {idx: rank for rank, idx in enumerate(lex_order, start=1)}
    vec_rank = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

    total_w = max(1e-9, float(config.lexical_weight) + float(config.vector_weight))
    w_lex = float(config.lexical_weight) / total_w
    w_vec = float(config.vector_weight) / total_w
    q_blend = max(0.0, min(1.0, float(config.quantile_blend)))
    rrf_k = max(1, int(config.rrf_k))

    scored_rows: list[tuple[float, float, float, dict[str, object]]] = []
    for idx, rec in enumerate(raw_records):
        rl = lex_rank[idx]
        rv = vec_rank[idx]
        rrf_val = w_lex / (rrf_k + rl) + w_vec / (rrf_k + rv)
        ql = 1.0 - (rl - 1) / max(n_matched, 1)
        qv = 1.0 - (rv - 1) / max(n_matched, 1)
        quantile_val = w_lex * ql + w_vec * qv
        fused = (1.0 - q_blend) * rrf_val + q_blend * quantile_val
        scored_rows.append((fused, rrf_val, quantile_val, rec))

    scored_rows.sort(
        key=lambda item: (
            -round(item[0], 12),
            item[3]["chunk"].doc_id,  # type: ignore[union-attr]
            item[3]["chunk"].edition_id,  # type: ignore[union-attr]
            item[3]["chunk"].chunk_id,  # type: ignore[union-attr]
        )
    )

    hits: list[RetrievedChunkHit] = []
    for rank, (fused, rrf_val, quantile_val, rec) in enumerate(scored_rows[: max(1, int(config.top_k))], start=1):
        chunk: ClauseChunk = rec["chunk"]  # type: ignore[assignment]
        hits.append(
            RetrievedChunkHit(
                rank=rank,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                edition_id=chunk.edition_id,
                section_kind=chunk.section_kind,
                section_label=chunk.section_label,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                verbatim_text=chunk.verbatim_text,
                ipc_class=chunk.ipc_class,
                security_level=chunk.security_level,
                bm25_score=float(rec["bm25"]),
                vector_score=float(rec["vector"]),
                rrf_score=rrf_val,
                quantile_score=quantile_val,
                fused_score=fused,
                matched_terms=tuple(rec["matched"]),  # type: ignore[arg-type]
            )
        )

    return "OK", tuple(hits)


def naive_linear_fusion_order(
    bm25_scores: dict[str, float],
    vector_scores: dict[str, float],
    lexical_weight: float = 0.55,
    vector_weight: float = 0.45,
) -> list[str]:
    """Anti-pattern baseline: raw linear addition of heterogeneous BM25 and cosine scores."""
    keys = sorted(set(bm25_scores) | set(vector_scores))
    return sorted(
        keys,
        key=lambda cid: (
            -(lexical_weight * bm25_scores.get(cid, 0.0) + vector_weight * vector_scores.get(cid, 0.0)),
            cid,
        ),
    )


def compute_retrieval_metrics(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int = 5,
) -> RetrievalMetrics:
    """Compute Precision@k, Recall@k, MRR, and NDCG@k with strict 0/0 guard (TRAP-43)."""
    safe_k = max(0, int(k))
    rel_set = {doc_id for doc_id in relevant_doc_ids if doc_id}
    dedup_retrieved: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in dedup_retrieved:
            dedup_retrieved.append(doc_id)
    top_docs = dedup_retrieved[:safe_k] if safe_k > 0 else []

    if safe_k == 0:
        return RetrievalMetrics("INVALID_K", safe_k, 0.0, 0.0, 0.0, 0.0)
    if not rel_set and not top_docs:
        return RetrievalMetrics("EMPTY_BOTH", safe_k, 0.0, 0.0, 0.0, 0.0)
    if not rel_set:
        return RetrievalMetrics("NO_RELEVANT_LABELS", safe_k, 0.0, 0.0, 0.0, 0.0)
    if not top_docs:
        return RetrievalMetrics("EMPTY_RETRIEVAL", safe_k, 0.0, 0.0, 0.0, 0.0)

    hits = [1 if doc_id in rel_set else 0 for doc_id in top_docs]
    precision = sum(hits) / len(top_docs)
    recall = sum(hits) / len(rel_set)

    mrr = 0.0
    for idx, flag in enumerate(hits, start=1):
        if flag == 1:
            mrr = 1.0 / idx
            break

    dcg = sum(flag / math.log2(idx + 1) for idx, flag in enumerate(hits, start=1))
    ideal_len = min(safe_k, len(rel_set))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_len + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return RetrievalMetrics(
        status_code="OK",
        k=safe_k,
        precision_at_k=precision,
        recall_at_k=recall,
        mrr=mrr,
        ndcg_at_k=ndcg,
    )
