from __future__ import annotations

import sys
import types
import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from truthgraph.db.models import EMBEDDING_DIM, Section, Snapshot, Source
from truthgraph.db.session import Base
from truthgraph.ingestion.service import _build_tsv_value
from truthgraph.ml.embeddings import HashFakeEmbeddingProvider
from truthgraph.ml.nli import (
    DebertaNLIVerifier,
    MockNLIVerifier,
    NLIScores,
    chunk_premise_for_verifier,
    window_text,
)
from truthgraph.retrieval.hybrid import (
    RRF_K,
    RetrievedSection,
    _build_pg_dense_query,
    _build_pg_lexical_query,
    reciprocal_rank_fusion,
    retrieve_sections,
)
from truthgraph.verification.gate import (
    EvidenceMatch,
    VerificationThresholds,
    verify_claim_against_sections,
)
from truthgraph.verification.symbols import verify_code_symbols


def _make_sqlite_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return engine


def _seed_source_snapshot(
    session: Session,
    external_key: str,
    version_id: str,
) -> tuple[Source, Snapshot]:
    source = session.query(Source).filter_by(external_key=external_key).first()
    if source is None:
        source = Source(
            connector_type="github_docs",
            external_key=external_key,
            display_name=external_key,
        )
        session.add(source)
        session.flush()
    now = datetime.now(UTC)
    snapshot = Snapshot(
        source_id=source.id,
        version_id=version_id,
        published_at=now,
        ingested_at=now,
        impact_status="completed",
    )
    session.add(snapshot)
    session.flush()
    return source, snapshot


def _add_section(
    session: Session,
    source: Source,
    snapshot: Snapshot,
    section_key: str,
    title: str,
    content: str,
    embedding: list[float],
    *,
    is_current: bool = True,
) -> Section:
    now = datetime.now(UTC)
    row = Section(
        snapshot_id=snapshot.id,
        source_id=source.id,
        section_key=section_key,
        title=title,
        content=content,
        content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        tsv=_build_tsv_value("sqlite", title, content),
        embedding=embedding,
        entities=[],
        valid_from=now,
        valid_until=None if is_current else now,
        is_current=is_current,
    )
    session.add(row)
    session.flush()
    return row


def _basis_vec(index: int, dim: int = EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


class FixedQueryEmbedder:
    def __init__(self, vec: list[float]) -> None:
        self._vec = vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vec) for _ in texts]


def _make_retrieved(
    *,
    source_id: uuid.UUID | None = None,
    snapshot_id: uuid.UUID | None = None,
    section_key: str = "docs/guide.md#intro",
    version_id: str = "v2.0.0",
    title: str = "Guide",
    content: str = "Some content.",
    rrf_score: float = 0.03,
) -> RetrievedSection:
    return RetrievedSection(
        section_id=uuid.uuid4(),
        source_id=source_id or uuid.uuid4(),
        snapshot_id=snapshot_id or uuid.uuid4(),
        section_key=section_key,
        version_id=version_id,
        title=title,
        content=content,
        rrf_score=rrf_score,
    )


def test_reciprocal_rank_fusion_formula_and_dedup():
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    scores = reciprocal_rank_fusion([[a, b, a], [b, c]], k=RRF_K)
    assert scores[a] == pytest.approx(1.0 / (60 + 1))
    assert scores[b] == pytest.approx(1.0 / (60 + 2) + 1.0 / (60 + 1))
    assert scores[c] == pytest.approx(1.0 / (60 + 2))
    assert scores[b] > scores[a] > scores[c]


def test_retrieve_sections_rrf_boosts_dual_lexical_and_vector_match():
    engine = _make_sqlite_engine()
    query_vec = _basis_vec(0)
    near_vec = np.asarray(_basis_vec(0)) * 0.9 + np.asarray(_basis_vec(1)) * 0.43588989
    near_vec = (near_vec / np.linalg.norm(near_vec)).tolist()
    ortho_vec = _basis_vec(1)
    mid_vec = (np.asarray(_basis_vec(0)) * 0.5 + np.asarray(_basis_vec(1)) * 0.8660254).tolist()

    with Session(engine) as session:
        source, snap = _seed_source_snapshot(session, "pydantic/pydantic", "v2.0.0")
        both_sec = _add_section(
            session,
            source,
            snap,
            "validators.md#both",
            "Validators",
            "Use @validator for legacy field validation in models.",
            near_vec,
        )
        vec_only_sec = _add_section(
            session,
            source,
            snap,
            "validators.md#vec",
            "Schema checks",
            "Run custom validation callbacks on model input values.",
            query_vec,
        )
        lex_only_sec = _add_section(
            session,
            source,
            snap,
            "validators.md#lex",
            "Migration",
            "The @validator decorator triggers @validator hooks twice with --strict.",
            ortho_vec,
        )
        prose_only_sec = _add_section(
            session,
            source,
            snap,
            "validators.md#prose",
            "Prose",
            "A validator validates data without any decorator syntax.",
            mid_vec,
        )
        session.commit()

        results = retrieve_sections(
            session,
            "@validator",
            FixedQueryEmbedder(query_vec),
            top_k=3,
        )

    assert len(results) == 3
    assert results[0].section_id == both_sec.id
    assert results[0].rrf_score == pytest.approx(1.0 / (60 + 2) + 1.0 / (60 + 2))
    assert {r.section_id for r in results} == {both_sec.id, vec_only_sec.id, lex_only_sec.id}
    assert prose_only_sec.id not in {r.section_id for r in results}


def test_retrieve_sections_respects_is_current_as_of_version_and_source_filter():
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider()

    with Session(engine) as session:
        src1, snap_v1 = _seed_source_snapshot(session, "org/repo-a", "v1.0.0")
        _, snap_v2 = _seed_source_snapshot(session, "org/repo-a", "v2.0.0")
        src2, snap_other = _seed_source_snapshot(session, "org/repo-b", "v2.0.0")

        v1_text = "Pass --strict flag to enable validation."
        v2_text = "Pass --strict flag for v2 strict mode."
        other_text = "Pass --strict flag in repo B."

        v1_sec = _add_section(
            session,
            src1,
            snap_v1,
            "cli.md#flags",
            "CLI",
            v1_text,
            embedder.embed_texts([v1_text])[0],
            is_current=False,
        )
        v2_sec = _add_section(
            session,
            src1,
            snap_v2,
            "cli.md#flags",
            "CLI",
            v2_text,
            embedder.embed_texts([v2_text])[0],
            is_current=True,
        )
        other_sec = _add_section(
            session,
            src2,
            snap_other,
            "cli.md#flags",
            "CLI",
            other_text,
            embedder.embed_texts([other_text])[0],
            is_current=True,
        )
        session.commit()

        current = retrieve_sections(session, "--strict", embedder)
        assert {r.section_id for r in current} == {v2_sec.id, other_sec.id}
        assert v1_sec.id not in {r.section_id for r in current}

        as_of_v1 = retrieve_sections(session, "--strict", embedder, as_of_version="v1.0.0")
        assert [r.section_id for r in as_of_v1] == [v1_sec.id]
        assert as_of_v1[0].version_id == "v1.0.0"

        filtered = retrieve_sections(session, "--strict", embedder, source_ids=[src1.id])
        assert [r.section_id for r in filtered] == [v2_sec.id]

        empty_sources = retrieve_sections(session, "--strict", embedder, source_ids=[])
        assert empty_sources == []

        empty_query = retrieve_sections(session, "   ", embedder)
        assert empty_query == []


def test_postgres_hybrid_queries_compile_with_fts_and_pgvector():
    src_id = uuid.uuid4()
    query_vec = _basis_vec(3)
    pg_dialect = postgresql.dialect()

    lex_stmt = _build_pg_lexical_query("@validator", [src_id], None, limit=20)
    lex_sql = str(lex_stmt.compile(dialect=pg_dialect))
    assert "websearch_to_tsquery" in lex_sql
    assert "ts_rank_cd" in lex_sql
    assert "@@" in lex_sql
    assert "is_current" in lex_sql
    assert "LIMIT" in lex_sql

    dense_stmt = _build_pg_dense_query(query_vec, [src_id], "v1.0.0", limit=20)
    dense_sql = str(dense_stmt.compile(dialect=pg_dialect))
    dense_where = dense_sql.split("WHERE", 1)[1]
    assert "<=>" in dense_sql
    assert "version_id" in dense_where
    assert "is_current" not in dense_where
    assert "LIMIT" in dense_sql


def test_window_text_overlapping_sentence_and_single_long_line():
    assert window_text("   ") == []
    assert window_text("Short sentence.") == ["Short sentence."]

    with pytest.raises(ValueError):
        window_text("text", window_tokens=0, overlap_tokens=0)
    with pytest.raises(ValueError):
        window_text("text", window_tokens=100, overlap_tokens=100)

    # 100 sentences * 8 words = 800 tokens; tail fact sits past token 790.
    sentences = [
        f"Sentence {i} contains ordinary filler documentation words here." for i in range(100)
    ]
    sentences[-1] = "In version 2 the legacy @validator decorator is completely removed."
    long_doc = " ".join(sentences)
    windows = window_text(long_doc, window_tokens=300, overlap_tokens=60)
    assert len(windows) >= 3
    assert all(len(w.split()) <= 300 for w in windows)
    assert any("completely removed" in w for w in windows)
    # Overlap check: adjacent windows share text.
    assert set(windows[0].split()) & set(windows[1].split())

    # Single massive sentence without punctuation (>750 words).
    no_punct = " ".join(["filler"] * 720 + ["TAIL_MARKER_42"] + ["end"] * 20)
    sliced = window_text(no_punct, window_tokens=300, overlap_tokens=60)
    assert len(sliced) == 3
    assert all(len(w.split()) <= 300 for w in sliced)
    assert "TAIL_MARKER_42" in sliced[-1]


def test_deberta_verifier_lazy_import_error_and_label_mapping():
    with patch.dict(sys.modules, {"transformers": None, "torch": None}):
        with pytest.raises(ImportError, match=r"pip install -e '\.\[ml\]'"):
            DebertaNLIVerifier()

    fake_torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> bool:
            return False

    class _FakeTensor:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def tolist(self) -> list[float]:
            return list(self._values)

    fake_torch.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    fake_torch.softmax = lambda logits, dim=-1: [_FakeTensor([0.1, 0.2, 0.7])]  # type: ignore[attr-defined]

    tokenizer_kwargs: list[dict[str, Any]] = []
    tokenizer_batches: list[tuple[list[str], list[str]]] = []

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, _name: str) -> _FakeTokenizer:
            return cls()

        def __call__(
            self,
            premises: list[str],
            hypotheses: list[str],
            **kwargs: Any,
        ) -> dict[str, Any]:
            tokenizer_batches.append((list(premises), list(hypotheses)))
            tokenizer_kwargs.append(kwargs)
            return {"input_ids": [[1, 2, 3] for _ in premises]}

    class _FakeModel:
        config = types.SimpleNamespace(
            id2label={0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
        )

        @classmethod
        def from_pretrained(cls, _name: str) -> _FakeModel:
            return cls()

        def eval(self) -> _FakeModel:
            return self

        def __call__(self, **kwargs: Any) -> Any:
            return types.SimpleNamespace(logits=[[0.1, 0.2, 0.7] for _ in kwargs["input_ids"]])

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    fake_transformers.AutoModelForSequenceClassification = _FakeModel  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
        verifier = DebertaNLIVerifier()
        assert verifier.score_pairs([]) == []
        assert verifier._model is None
        scores = verifier.score_pair("premise", "hypothesis")

    assert scores == NLIScores(entailment=0.7, neutral=0.2, contradiction=0.1)
    assert tokenizer_batches == [(["premise"], ["hypothesis"])]
    assert tokenizer_kwargs == [
        {
            "return_tensors": "pt",
            "truncation": "only_first",
            "padding": True,
            "max_length": 512,
        }
    ]


def test_deberta_score_pairs_batches_in_chunks_of_16():
    fake_torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> bool:
            return False

    class _FakeTensor:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def tolist(self) -> list[float]:
            return list(self._values)

    fake_torch.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    fake_torch.softmax = lambda logits, dim=-1: [_FakeTensor(row) for row in logits]  # type: ignore[attr-defined]

    batch_sizes: list[int] = []

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, _name: str) -> _FakeTokenizer:
            return cls()

        def __call__(
            self,
            premises: list[str],
            _hypotheses: list[str],
            **_kwargs: Any,
        ) -> dict[str, Any]:
            batch_sizes.append(len(premises))
            return {"input_ids": [[int(p)] for p in premises]}

    class _FakeModel:
        config = types.SimpleNamespace(
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"}
        )

        @classmethod
        def from_pretrained(cls, _name: str) -> _FakeModel:
            return cls()

        def eval(self) -> _FakeModel:
            return self

        def __call__(self, **kwargs: Any) -> Any:
            return types.SimpleNamespace(
                logits=[[idx / 20.0, 1.0 - idx / 20.0, 0.0] for [idx] in kwargs["input_ids"]]
            )

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    fake_transformers.AutoModelForSequenceClassification = _FakeModel  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
        verifier = DebertaNLIVerifier()
        pairs = [(str(i), "hyp") for i in range(20)]
        results = verifier.score_pairs(pairs)

    assert batch_sizes == [16, 4]
    assert len(results) == 20
    assert results[0].entailment == pytest.approx(0.0)
    assert results[19].entailment == pytest.approx(19 / 20.0)


def test_deberta_chunk_premise_respects_subword_token_budget():
    fake_torch = types.ModuleType("torch")
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = object  # type: ignore[attr-defined]
    fake_transformers.AutoModelForSequenceClassification = object  # type: ignore[attr-defined]

    class _SubwordTokenizer:
        def __init__(self) -> None:
            self._vocab: dict[str, int] = {}
            self._inv: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            ids: list[int] = []
            for tok in text.split():
                if tok not in self._vocab:
                    self._vocab[tok] = len(self._inv)
                    self._inv.append(tok)
                ids.append(self._vocab[tok])
            return ids

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            assert skip_special_tokens is True
            return " ".join(self._inv[i] for i in token_ids)

    with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
        verifier = DebertaNLIVerifier(max_length=512)

    tok = _SubwordTokenizer()
    verifier._tokenizer = tok

    hypothesis = " ".join(f"h{i}" for i in range(108))  # len(hyp_ids) == 108 -> budget == 400
    premise = " ".join(f"t{i}" for i in range(950))
    expected_budget = 512 - 108 - 4

    assert verifier.chunk_premise("   ", hypothesis) == []
    chunks = chunk_premise_for_verifier(premise, hypothesis, verifier, overlap_tokens=60)
    assert len(chunks) == 3
    for chunk in chunks:
        chunk_ids = tok.encode(chunk, add_special_tokens=False)
        assert len(chunk_ids) <= expected_budget
        assert len(chunk_ids) + len(tok.encode(hypothesis, add_special_tokens=False)) + 4 <= 512
    assert "t949" in chunks[-1]
    assert len(set(chunks[0].split()) & set(chunks[1].split())) == 60

    fallback_chunks = chunk_premise_for_verifier(
        premise, hypothesis, MockNLIVerifier(), window_tokens=300, overlap_tokens=60
    )
    assert fallback_chunks == window_text(premise, window_tokens=300, overlap_tokens=60)


def test_long_section_tail_fact_caught_via_window_aggregation():
    filler = " ".join(["documentation"] * 720)
    support_doc = f"{filler}. The default timeout is 30 seconds."
    contra_doc = f"{filler}. The default timeout is NOT 30 seconds."
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    def _support_scorer(premise: str, _hypothesis: str) -> NLIScores:
        if "timeout is 30 seconds" in premise:
            return NLIScores(entailment=0.92, neutral=0.06, contradiction=0.02)
        return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)

    sup_sec = _make_retrieved(title="Config", content=support_doc)
    sup_verdict = verify_claim_against_sections(
        "The default timeout is 30 seconds.",
        "verifiable_fact",
        [sup_sec],
        MockNLIVerifier(_support_scorer),
        thresholds,
    )
    assert sup_verdict.verdict == "supported"
    assert sup_verdict.best_entailment == pytest.approx(0.92)
    assert [m.section_id for m in sup_verdict.evidence_matches] == [sup_sec.section_id]

    def _contra_scorer(premise: str, _hypothesis: str) -> NLIScores:
        if "NOT 30 seconds" in premise:
            return NLIScores(entailment=0.02, neutral=0.05, contradiction=0.93)
        return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)

    con_sec = _make_retrieved(title="Config", content=contra_doc)
    con_verdict = verify_claim_against_sections(
        "The default timeout is 30 seconds.",
        "verifiable_fact",
        [con_sec],
        MockNLIVerifier(_contra_scorer),
        thresholds,
    )
    assert con_verdict.verdict == "contradicted"
    assert con_verdict.best_contradiction == pytest.approx(0.93)
    assert [m.section_id for m in con_verdict.evidence_matches] == [con_sec.section_id]


def test_multi_sentence_claim_triggers_single_concatenated_top2_window_check():
    part_a = "Part A defines retry_count."
    part_b = "Part B sets backoff to 5s."
    filler = " ".join(["middle"] * 400)
    content = f"{part_a} {filler}. {part_b}"
    sec = _make_retrieved(title="Retries", content=content)
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    def _scorer(premise: str, _hypothesis: str) -> NLIScores:
        has_a = part_a in premise
        has_b = part_b in premise
        if has_a and has_b:
            return NLIScores(entailment=0.91, neutral=0.07, contradiction=0.02)
        if has_a:
            return NLIScores(entailment=0.58, neutral=0.40, contradiction=0.02)
        if has_b:
            return NLIScores(entailment=0.52, neutral=0.46, contradiction=0.02)
        return NLIScores(entailment=0.10, neutral=0.88, contradiction=0.02)

    verifier = MockNLIVerifier(_scorer)
    verdict = verify_claim_against_sections(
        "retry_count is defined and backoff is 5s.",
        "verifiable_fact",
        [sec],
        verifier,
        thresholds,
    )
    assert verdict.verdict == "supported"
    assert verdict.best_entailment == pytest.approx(0.91)
    # Exactly 1 extra concatenated top-2-window call beyond individual windows.
    raw_windows = window_text(f"{sec.title}\n\n{sec.content}", window_tokens=300, overlap_tokens=60)
    assert len(verifier.calls) == len(raw_windows) + 1
    assert part_a in verifier.calls[-1][0]
    assert part_b in verifier.calls[-1][0]


def test_top2_concatenated_window_stays_within_300_word_budget():
    part_a = "Part A defines retry_count."
    part_b = "Part B sets backoff to 5s."
    filler_1 = " ".join(["alpha"] * 280)
    filler_2 = " ".join(["beta"] * 280)
    # Two ~290-word windows totaling ~580 words before budgeting; evidence sits at start & end.
    content = f"{part_a} {filler_1}. {filler_2}. {part_b}"
    sec = _make_retrieved(title="Retries", content=content)
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    def _scorer(premise: str, _hypothesis: str) -> NLIScores:
        has_a = part_a in premise
        has_b = part_b in premise
        if has_a and has_b:
            return NLIScores(entailment=0.90, neutral=0.08, contradiction=0.02)
        if has_a:
            return NLIScores(entailment=0.59, neutral=0.39, contradiction=0.02)
        if has_b:
            return NLIScores(entailment=0.55, neutral=0.43, contradiction=0.02)
        return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)

    verifier = MockNLIVerifier(_scorer)
    verdict = verify_claim_against_sections(
        "retry_count is defined and backoff is 5s.",
        "verifiable_fact",
        [sec],
        verifier,
        thresholds,
    )
    assert verdict.verdict == "supported"
    raw_windows = window_text(f"{sec.title}\n\n{sec.content}", window_tokens=300, overlap_tokens=60)
    assert len(raw_windows) >= 2
    assert len(verifier.calls) == len(raw_windows) + 1
    concatenated_premise = verifier.calls[-1][0]
    assert len(concatenated_premise.split()) <= 300
    assert part_a in concatenated_premise
    assert part_b in concatenated_premise


def test_verify_code_symbols_checks_identifiers_flags_and_numbers():
    ok = verify_code_symbols(
        "Use `@validator` with `--strict` to raise ValidationError on code 422.",
        ["Decorate hooks with @validator and pass --strict; raises ValidationError (HTTP 422)."],
    )
    assert ok.passed is True
    assert ok.missing_symbols == []
    assert ok.mismatched_numbers == []

    missing = verify_code_symbols(
        "FastAPI raises FastError when validation fails.",
        ["FastAPI raises FastErrorHandler when validation fails."],
    )
    assert missing.passed is False
    assert missing.missing_symbols == ["FastError"]
    assert missing.mismatched_numbers == []

    flag_boundary = verify_code_symbols(
        "Enable `--strict` mode.",
        ["Enable --strict-mode for strict checks."],
    )
    assert flag_boundary.passed is False
    assert flag_boundary.missing_symbols == ["--strict"]

    num_mismatch = verify_code_symbols(
        "Default timeout is 30 with API v2.0.1.",
        ["Default timeout is 300 with API v1.10.0."],
    )
    assert num_mismatch.passed is False
    assert num_mismatch.missing_symbols == []
    assert set(num_mismatch.mismatched_numbers) == {"30", "v2.0.1"}

    inline_code = verify_code_symbols(
        "Set `max_length=100` in `Field`.",
        ["Field supports max_length: 100."],
    )
    assert inline_code.passed is True


def test_verify_code_symbols_regression_cases():
    prose_caps = verify_code_symbols(
        "The @validator does NOT raise ValueError.",
        ["The @validator does not raise ValueError."],
    )
    assert prose_caps.passed is True
    assert prose_caps.missing_symbols == []
    assert prose_caps.mismatched_numbers == []

    const_with_underscore = verify_code_symbols(
        "Set MAX_RETRIES before connecting.",
        ["Configure retry limits before connecting."],
    )
    assert const_with_underscore.passed is False
    assert const_with_underscore.missing_symbols == ["MAX_RETRIES"]

    code_span_upper = verify_code_symbols(
        "Format responses as `JSON`.",
        ["Format responses as text."],
    )
    assert code_span_upper.passed is False
    assert code_span_upper.missing_symbols == ["JSON"]

    py_mismatch = verify_code_symbols(
        "Requires `python3.11`.",
        ["Requires python3.12."],
    )
    assert py_mismatch.passed is False
    assert py_mismatch.missing_symbols == ["python3.11"]

    py_match = verify_code_symbols(
        "Requires `python3.11`.",
        ["Requires python3.11."],
    )
    assert py_match.passed is True

    ver_no_leak = verify_code_symbols(
        "Requires `v2.0.1`.",
        ["Requires v1.9.0."],
    )
    assert ver_no_leak.passed is False
    assert ver_no_leak.missing_symbols == []
    assert ver_no_leak.mismatched_numbers == ["v2.0.1"]

    ver_match = verify_code_symbols(
        "Requires `v2.0.1`.",
        ["Requires v2.0.1."],
    )
    assert ver_match.passed is True


def test_retrieve_sections_matches_sentence_final_decorator():
    engine = _make_sqlite_engine()
    query_vec = _basis_vec(0)
    ortho_vec = _basis_vec(1)

    with Session(engine) as session:
        source, snap = _seed_source_snapshot(session, "pydantic/pydantic", "v2.0.0")
        target = _add_section(
            session,
            source,
            snap,
            "validators.md#legacy",
            "Legacy",
            "Legacy decorator is @validator.",
            ortho_vec,
        )
        _add_section(
            session,
            source,
            snap,
            "validators.md#other",
            "Other",
            "Unrelated guidance.",
            ortho_vec,
        )
        session.commit()

        results = retrieve_sections(session, "@validator", FixedQueryEmbedder(query_vec), top_k=2)

    assert len(results) == 2
    assert results[0].section_id == target.id
    # Dual-rank vs dense-only: target gets both lexical rank 1 and dense rank.
    assert results[0].rrf_score > results[1].rrf_score


def test_code_assertion_missing_symbol_fails_immediately_even_with_high_nli():
    sec = _make_retrieved(
        title="Errors",
        content="FastAPI raises RequestValidationError when inputs are invalid.",
    )
    verifier = MockNLIVerifier(
        default_scores=NLIScores(entailment=0.99, neutral=0.01, contradiction=0.0)
    )
    verdict = verify_claim_against_sections(
        "FastAPI raises FastError on invalid input.",
        "code_assertion",
        [sec],
        verifier,
        VerificationThresholds(),
    )
    assert verdict.verdict == "unsupported"
    assert verdict.best_entailment == 0.0
    assert verdict.evidence_matches == []
    assert verifier.calls == []


def test_rederived_provenance_picks_highest_entailing_across_all_sections():
    snap = uuid.uuid4()
    src = uuid.uuid4()
    sec1 = _make_retrieved(source_id=src, snapshot_id=snap, section_key="a.md#1", content="alpha")
    sec2 = _make_retrieved(source_id=src, snapshot_id=snap, section_key="a.md#2", content="beta")
    sec3 = _make_retrieved(source_id=src, snapshot_id=snap, section_key="a.md#3", content="gamma")

    def _scorer(premise: str, _hypothesis: str) -> NLIScores:
        if "gamma" in premise:
            return NLIScores(entailment=0.94, neutral=0.05, contradiction=0.01)
        if "alpha" in premise:
            return NLIScores(entailment=0.78, neutral=0.20, contradiction=0.02)
        return NLIScores(entailment=0.20, neutral=0.75, contradiction=0.05)

    verdict = verify_claim_against_sections(
        "Claim text",
        "verifiable_fact",
        [sec1, sec2, sec3],
        MockNLIVerifier(_scorer),
        VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45),
    )
    assert verdict.verdict == "supported"
    assert verdict.best_entailment == pytest.approx(0.94)
    assert verdict.evidence_matches == [
        EvidenceMatch(
            section_id=sec3.section_id,
            source_id=src,
            section_key="a.md#3",
            version_id=sec3.version_id,
            nli_label="entailment",
            score=pytest.approx(0.94),
        ),
        EvidenceMatch(
            section_id=sec1.section_id,
            source_id=src,
            section_key="a.md#1",
            version_id=sec1.version_id,
            nli_label="entailment",
            score=pytest.approx(0.78),
        ),
    ]


def test_version_scoped_conflict_detection():
    src1 = uuid.uuid4()
    src2 = uuid.uuid4()
    snap_v1 = uuid.uuid4()
    snap_v2 = uuid.uuid4()
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    def _scorer(premise: str, _hypothesis: str) -> NLIScores:
        if "YES_SUPPORT" in premise:
            return NLIScores(entailment=0.88, neutral=0.10, contradiction=0.02)
        return NLIScores(entailment=0.04, neutral=0.10, contradiction=0.86)

    # Same snapshot -> conflicting.
    same_a = _make_retrieved(
        source_id=src1, snapshot_id=snap_v2, version_id="v2.0", content="YES_SUPPORT"
    )
    same_b = _make_retrieved(
        source_id=src1, snapshot_id=snap_v2, version_id="v2.0", content="NO_CONTRA"
    )
    same_verdict = verify_claim_against_sections(
        "Feature is enabled.",
        "verifiable_fact",
        [same_a, same_b],
        MockNLIVerifier(_scorer),
        thresholds,
    )
    assert same_verdict.verdict == "conflicting"
    assert set(same_verdict.conflicting_section_ids) == {same_a.section_id, same_b.section_id}

    # Same source, different version/snapshot (v1 vs v2) -> NOT conflicting.
    diff_v1 = _make_retrieved(
        source_id=src1, snapshot_id=snap_v1, version_id="v1.0", content="YES_SUPPORT"
    )
    diff_v2 = _make_retrieved(
        source_id=src1, snapshot_id=snap_v2, version_id="v2.0", content="NO_CONTRA"
    )
    cross_ver_verdict = verify_claim_against_sections(
        "Feature is enabled.",
        "verifiable_fact",
        [diff_v1, diff_v2],
        MockNLIVerifier(_scorer),
        thresholds,
    )
    assert cross_ver_verdict.verdict == "contradicted"
    assert cross_ver_verdict.conflicting_section_ids == []

    # Different active sources -> conflicting.
    multi_a = _make_retrieved(
        source_id=src1, snapshot_id=snap_v1, version_id="pydantic-v2", content="YES_SUPPORT"
    )
    multi_b = _make_retrieved(
        source_id=src2, snapshot_id=snap_v2, version_id="fastapi-0.115", content="NO_CONTRA"
    )
    multi_verdict = verify_claim_against_sections(
        "Feature is enabled.",
        "verifiable_fact",
        [multi_a, multi_b],
        MockNLIVerifier(_scorer),
        thresholds,
    )
    assert multi_verdict.verdict == "conflicting"
    assert set(multi_verdict.conflicting_section_ids) == {multi_a.section_id, multi_b.section_id}


def test_three_zone_thresholding_and_empty_sections():
    sec = _make_retrieved(content="Ambiguous guidance.")
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    uncertain = verify_claim_against_sections(
        "Some claim.",
        "verifiable_fact",
        [sec],
        MockNLIVerifier(
            default_scores=NLIScores(entailment=0.55, neutral=0.40, contradiction=0.05)
        ),
        thresholds,
    )
    assert uncertain.verdict == "uncertain"
    assert uncertain.evidence_matches == []

    unsupported = verify_claim_against_sections(
        "Some claim.",
        "verifiable_fact",
        [sec],
        MockNLIVerifier(
            default_scores=NLIScores(entailment=0.30, neutral=0.60, contradiction=0.10)
        ),
        thresholds,
    )
    assert unsupported.verdict == "unsupported"
    assert unsupported.evidence_matches == []

    contradicted = verify_claim_against_sections(
        "Some claim.",
        "verifiable_fact",
        [sec],
        MockNLIVerifier(
            default_scores=NLIScores(entailment=0.10, neutral=0.15, contradiction=0.75)
        ),
        thresholds,
    )
    assert contradicted.verdict == "contradicted"
    assert [m.nli_label for m in contradicted.evidence_matches] == ["contradiction"]

    empty = verify_claim_against_sections(
        "Some claim.",
        "verifiable_fact",
        [],
        MockNLIVerifier(),
        thresholds,
    )
    assert empty.verdict == "unsupported"
    assert empty.best_entailment == 0.0
    assert empty.best_contradiction == 0.0


def test_verifiable_fact_fails_on_mismatched_numeric_or_explicit_symbol():
    sec = _make_retrieved(content="Defaults to timeout=300ms in v2.0.")
    always_entail = MockNLIVerifier(
        default_scores=NLIScores(entailment=0.95, neutral=0.04, contradiction=0.01)
    )
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    wrong_num = verify_claim_against_sections(
        "Defaults to timeout=500ms in v2.0.",
        "verifiable_fact",
        [sec],
        always_entail,
        thresholds,
    )
    assert wrong_num.verdict == "unsupported"
    assert wrong_num.evidence_matches == []

    wrong_version = verify_claim_against_sections(
        "Defaults to timeout=300ms in v3.0.",
        "verifiable_fact",
        [sec],
        always_entail,
        thresholds,
    )
    assert wrong_version.verdict == "unsupported"
    assert wrong_version.evidence_matches == []

    wrong_symbol = verify_claim_against_sections(
        "Defaults to `fake_timeout_option` in v2.0.",
        "verifiable_fact",
        [sec],
        always_entail,
        thresholds,
    )
    assert wrong_symbol.verdict == "unsupported"
    assert wrong_symbol.evidence_matches == []

    matching = verify_claim_against_sections(
        "Defaults to timeout=300ms in v2.0.",
        "verifiable_fact",
        [sec],
        always_entail,
        thresholds,
    )
    assert matching.verdict == "supported"


def test_contradiction_margin_prevents_overblocking_without_hiding_clear_contradictions():
    sec = _make_retrieved(content="Timeout behavior details.")
    thresholds = VerificationThresholds(
        t_support=0.70, t_contradict=0.70, t_uncertain=0.45, contradiction_margin=0.15
    )

    borderline = verify_claim_against_sections(
        "Claim text.",
        "verifiable_fact",
        [sec],
        MockNLIVerifier(
            default_scores=NLIScores(entailment=0.78, neutral=0.05, contradiction=0.72)
        ),
        thresholds,
    )
    assert borderline.verdict == "supported"
    assert [m.nli_label for m in borderline.evidence_matches] == ["entailment"]

    clear_contra = verify_claim_against_sections(
        "Claim text.",
        "verifiable_fact",
        [sec],
        MockNLIVerifier(
            default_scores=NLIScores(entailment=0.10, neutral=0.05, contradiction=0.85)
        ),
        thresholds,
    )
    assert clear_contra.verdict == "contradicted"
    assert [m.nli_label for m in clear_contra.evidence_matches] == ["contradiction"]

    ambiguous = verify_claim_against_sections(
        "Claim text.",
        "verifiable_fact",
        [sec],
        MockNLIVerifier(
            default_scores=NLIScores(entailment=0.60, neutral=0.05, contradiction=0.72)
        ),
        thresholds,
    )
    assert ambiguous.verdict == "uncertain"
    assert ambiguous.evidence_matches == []


def test_batched_score_pairs_called_once_per_section_and_early_stops_on_entailment():
    filler = " ".join(["documentation"] * 720)
    sec = _make_retrieved(title="Config", content=f"{filler}. Timeout is enabled.")
    thresholds = VerificationThresholds(t_support=0.70, t_contradict=0.70, t_uncertain=0.45)

    class _SpyBatchVerifier:
        def __init__(self) -> None:
            self.score_pairs_calls: list[list[tuple[str, str]]] = []
            self.score_pair_calls: list[tuple[str, str]] = []

        def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
            self.score_pair_calls.append((premise, hypothesis))
            return NLIScores(entailment=0.10, neutral=0.85, contradiction=0.05)

        def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
            self.score_pairs_calls.append(list(pairs))
            return [
                NLIScores(entailment=0.88, neutral=0.08, contradiction=0.04)
                if "Timeout is enabled" in premise
                else NLIScores(entailment=0.10, neutral=0.85, contradiction=0.05)
                for premise, _ in pairs
            ]

    spy = _SpyBatchVerifier()
    verdict = verify_claim_against_sections(
        "Timeout is enabled.",
        "verifiable_fact",
        [sec],
        spy,
        thresholds,
    )
    expected_windows = window_text(f"{sec.title}\n\n{sec.content}", 300, 60)
    assert len(expected_windows) >= 3
    assert verdict.verdict == "supported"
    assert len(spy.score_pairs_calls) == 1
    assert len(spy.score_pairs_calls[0]) == len(expected_windows)
    assert spy.score_pair_calls == []

    # Verifier implementing only score_pair (like _CountingNLIVerifier) falls back cleanly.
    class _SingleOnlyVerifier:
        def __init__(self) -> None:
            self.calls = 0

        def score_pair(self, premise: str, _hypothesis: str) -> NLIScores:
            self.calls += 1
            if "Timeout is enabled" in premise:
                return NLIScores(entailment=0.85, neutral=0.10, contradiction=0.05)
            return NLIScores(entailment=0.10, neutral=0.85, contradiction=0.05)

    single_only = _SingleOnlyVerifier()
    fallback_verdict = verify_claim_against_sections(
        "Timeout is enabled.",
        "verifiable_fact",
        [sec],
        single_only,  # type: ignore[arg-type]
        thresholds,
    )
    assert fallback_verdict.verdict == "supported"
    assert single_only.calls == len(expected_windows)
