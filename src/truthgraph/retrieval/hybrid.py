from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from truthgraph.db.models import Section, Snapshot
from truthgraph.ml.embeddings import EmbeddingProvider

RRF_K = 60
CANDIDATE_POOL_SIZE = 20

_LEXICAL_TOKEN_RE = re.compile(
    r"@[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    r"|--[A-Za-z][A-Za-z0-9_-]*"
    r"|[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*"
)


@dataclass(frozen=True, slots=True)
class RetrievedSection:
    """Section candidate returned by hybrid lexical + vector RRF retrieval."""

    section_id: uuid.UUID
    source_id: uuid.UUID
    snapshot_id: uuid.UUID
    section_key: str
    version_id: str
    title: str
    content: str
    rrf_score: float


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[uuid.UUID]],
    *,
    k: int = RRF_K,
) -> dict[uuid.UUID, float]:
    """Fuse 1-indexed ranked ID lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    scores: dict[uuid.UUID, float] = {}
    for ranked in ranked_lists:
        seen_in_list: set[uuid.UUID] = set()
        for rank, item_id in enumerate(ranked, start=1):
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def _build_base_filters(
    source_ids: list[uuid.UUID] | None,
    as_of_version: str | None,
) -> list[object]:
    filters: list[object] = []
    if as_of_version is not None:
        filters.append(Snapshot.version_id == as_of_version)
    else:
        filters.append(Section.is_current.is_(True))
    if source_ids is not None:
        filters.append(Section.source_id.in_(source_ids))
    return filters


def _build_pg_lexical_query(
    query: str,
    source_ids: list[uuid.UUID] | None,
    as_of_version: str | None,
    *,
    limit: int = CANDIDATE_POOL_SIZE,
) -> Select[tuple[Section, str]]:
    """Build PostgreSQL websearch_to_tsquery + ts_rank_cd lexical retrieval statement."""
    ts_query = func.websearch_to_tsquery("english", query)
    rank_expr = func.ts_rank_cd(Section.tsv, ts_query)
    filters = _build_base_filters(source_ids, as_of_version)
    return (
        select(Section, Snapshot.version_id)
        .join(Snapshot, Section.snapshot_id == Snapshot.id)
        .where(*filters, Section.tsv.is_not(None), Section.tsv.op("@@")(ts_query))
        .order_by(rank_expr.desc(), Section.id.asc())
        .limit(limit)
    )


def _build_pg_dense_query(
    query_vec: list[float],
    source_ids: list[uuid.UUID] | None,
    as_of_version: str | None,
    *,
    limit: int = CANDIDATE_POOL_SIZE,
) -> Select[tuple[Section, str]]:
    """Build PostgreSQL pgvector cosine distance retrieval statement."""
    dist_expr = Section.embedding.cosine_distance(query_vec)
    filters = _build_base_filters(source_ids, as_of_version)
    return (
        select(Section, Snapshot.version_id)
        .join(Snapshot, Section.snapshot_id == Snapshot.id)
        .where(*filters, Section.embedding.is_not(None))
        .order_by(dist_expr.asc(), Section.id.asc())
        .limit(limit)
    )


def _tokenize_lexical(text: str) -> list[str]:
    """Tokenize text while keeping decorators (`@validator`) and CLI flags (`--strict`) intact."""
    return [tok.lower() for tok in _LEXICAL_TOKEN_RE.findall(text)]


def _rank_lexical_bm25(
    query: str,
    rows: list[tuple[Section, str]],
    *,
    limit: int = CANDIDATE_POOL_SIZE,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[uuid.UUID]:
    query_tokens = list(dict.fromkeys(_tokenize_lexical(query)))
    if not query_tokens or not rows:
        return []

    doc_counters: list[tuple[uuid.UUID, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for section, _version_id in rows:
        tokens = _tokenize_lexical(f"{section.title} {section.content}")
        counter = Counter(tokens)
        doc_len = len(tokens)
        total_len += doc_len
        doc_counters.append((section.id, counter, doc_len))
        for q_tok in query_tokens:
            if counter.get(q_tok, 0) > 0:
                df[q_tok] += 1

    num_docs = len(rows)
    avg_dl = (total_len / num_docs) if num_docs > 0 else 1.0
    if avg_dl == 0.0:
        avg_dl = 1.0

    scored: list[tuple[float, str, uuid.UUID]] = []
    for sec_id, counter, doc_len in doc_counters:
        score = 0.0
        for q_tok in query_tokens:
            tf = counter.get(q_tok, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (num_docs - df[q_tok] + 0.5) / (df[q_tok] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_dl))
            score += idf * (tf * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((score, str(sec_id), sec_id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:limit]]


def _rank_dense_cosine(
    query_vec: list[float],
    rows: list[tuple[Section, str]],
    *,
    limit: int = CANDIDATE_POOL_SIZE,
) -> list[uuid.UUID]:
    q_arr = np.asarray(query_vec, dtype=np.float64)
    q_norm = float(np.linalg.norm(q_arr))
    if q_norm == 0.0:
        return []

    scored: list[tuple[float, str, uuid.UUID]] = []
    for section, _version_id in rows:
        if section.embedding is None:
            continue
        vec = np.asarray(section.embedding, dtype=np.float64)
        v_norm = float(np.linalg.norm(vec))
        if v_norm == 0.0:
            continue
        sim = float((q_arr @ vec) / (q_norm * v_norm))
        scored.append((sim, str(section.id), section.id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:limit]]


def _to_retrieved_sections(
    fused_scores: dict[uuid.UUID, float],
    rows_by_id: dict[uuid.UUID, tuple[Section, str]],
    top_k: int,
) -> list[RetrievedSection]:
    ordered = sorted(
        fused_scores.items(),
        key=lambda item: (
            -item[1],
            rows_by_id[item[0]][0].section_key,
            str(item[0]),
        ),
    )
    results: list[RetrievedSection] = []
    for sec_id, rrf_score in ordered[:top_k]:
        section, version_id = rows_by_id[sec_id]
        results.append(
            RetrievedSection(
                section_id=section.id,
                source_id=section.source_id,
                snapshot_id=section.snapshot_id,
                section_key=section.section_key,
                version_id=version_id,
                title=section.title,
                content=section.content,
                rrf_score=rrf_score,
            )
        )
    return results


def retrieve_sections(
    session: Session,
    query: str,
    embedder: EmbeddingProvider,
    source_ids: list[uuid.UUID] | None = None,
    as_of_version: str | None = None,
    top_k: int = 6,
) -> list[RetrievedSection]:
    """Retrieve sections via hybrid lexical + dense vector search fused with RRF (k=60)."""
    if top_k <= 0 or not query.strip():
        return []
    if source_ids is not None and len(source_ids) == 0:
        return []

    query_vecs = embedder.embed_texts([query])
    if len(query_vecs) != 1:
        raise ValueError(f"Embedder returned {len(query_vecs)} vectors for 1 query")
    query_vec = query_vecs[0]

    dialect_name = session.get_bind().dialect.name
    rows_by_id: dict[uuid.UUID, tuple[Section, str]] = {}

    if dialect_name == "postgresql":
        lex_rows = list(
            session.execute(
                _build_pg_lexical_query(
                    query,
                    source_ids,
                    as_of_version,
                    limit=CANDIDATE_POOL_SIZE,
                )
            ).all()
        )
        dense_rows = list(
            session.execute(
                _build_pg_dense_query(
                    query_vec,
                    source_ids,
                    as_of_version,
                    limit=CANDIDATE_POOL_SIZE,
                )
            ).all()
        )
        lexical_ids = [row[0].id for row in lex_rows]
        dense_ids = [row[0].id for row in dense_rows]
        for section, version_id in lex_rows:
            rows_by_id[section.id] = (section, version_id)
        for section, version_id in dense_rows:
            rows_by_id[section.id] = (section, version_id)
    else:
        filters = _build_base_filters(source_ids, as_of_version)
        rows = list(
            session.execute(
                select(Section, Snapshot.version_id)
                .join(Snapshot, Section.snapshot_id == Snapshot.id)
                .where(*filters)
            ).all()
        )
        if not rows:
            return []
        lexical_ids = _rank_lexical_bm25(query, rows, limit=CANDIDATE_POOL_SIZE)
        dense_ids = _rank_dense_cosine(query_vec, rows, limit=CANDIDATE_POOL_SIZE)
        for section, version_id in rows:
            rows_by_id[section.id] = (section, version_id)

    fused = reciprocal_rank_fusion([lexical_ids, dense_ids], k=RRF_K)
    return _to_retrieved_sections(fused, rows_by_id, top_k)
