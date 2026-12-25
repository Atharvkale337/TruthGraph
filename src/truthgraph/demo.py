from __future__ import annotations

import argparse
import html
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from truthgraph.api.app import DEFAULT_BENCHMARK_RESULTS_PATH, create_app
from truthgraph.db.models import (
    Answer,
    CandidateRepair,
    Claim,
    ClaimEvidence,
    InvalidationEvent,
    Section,
    SectionDiff,
    Snapshot,
    Source,
    SyncRun,
)
from truthgraph.db.session import Base
from truthgraph.ingestion.diff_engine import compute_content_hash
from truthgraph.ingestion.entities import extract_entities
from truthgraph.llm.client import LLMError, LLMResponse
from truthgraph.ml.embeddings import EmbeddingProvider, HashFakeEmbeddingProvider
from truthgraph.ml.nli import MockNLIVerifier
from truthgraph.verification.prompts import (
    DecomposedClaim,
    DraftAnswerPayload,
    RepairAnswerPayload,
)

T = TypeVar("T", bound=BaseModel)

DEFAULT_FRONTEND_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"

_SOURCE_DOC_RE = re.compile(
    r'<source_document\s+id="[^"]*"\s+version="([^"]*)">\s*(.*?)\s*</source_document>',
    re.DOTALL,
)
_REQUESTED_VERSION_RE = re.compile(r"^Requested version:\s*(.+)$", re.MULTILINE)
_QUESTION_BLOCK_RE = re.compile(r"Question:\n(.*?)\n\nReference documents:", re.DOTALL)
_DRAFT_BLOCK_RE = re.compile(r"External draft:\n(.*?)\n\nReference documents:", re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9_@.-]+")
_CODE_HINT_RE = re.compile(r"`|@[A-Za-z_]|--[A-Za-z]|[A-Za-z_]\w*\(")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "with",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    return [piece.strip() for piece in _SENTENCE_SPLIT_RE.split(text.strip()) if piece.strip()]


def _to_claim(sentence: str) -> DecomposedClaim:
    claim_type = "code_assertion" if _CODE_HINT_RE.search(sentence) else "verifiable_fact"
    return DecomposedClaim(
        claim_text=sentence,
        claim_type=claim_type,
        entities=extract_entities(sentence),
    )


def _parse_source_docs(user_prompt: str) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for match in _SOURCE_DOC_RE.finditer(user_prompt):
        version = html.unescape(match.group(1)).strip()
        raw_body = match.group(2).strip()
        body = raw_body.replace("&lt;source_document", "<source_document").replace(
            "&lt;/source_document", "</source_document"
        )
        lines = body.splitlines()
        if lines and lines[0].startswith("Title: "):
            body = "\n".join(lines[1:]).strip()
        if body:
            docs.append((version, body))
    return docs


class DemoLLMClient:
    """Deterministic zero-key LLM client that answers strictly from retrieved demo sections."""

    def __init__(self, model: str = "demo-deterministic-v1") -> None:
        self.model = model

    def generate_json(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResponse]:
        if schema is RepairAnswerPayload:
            payload: BaseModel = RepairAnswerPayload(answer_text="", revisions=[])
        elif schema is DraftAnswerPayload:
            payload = self._build_draft_payload(user)
        else:
            raise LLMError(f"DemoLLMClient does not support schema {schema.__name__}")

        validated = schema.model_validate(payload.model_dump())
        raw_text = validated.model_dump_json()
        return validated, LLMResponse(
            text=raw_text,
            input_tokens=max(1, len(user.split())),
            output_tokens=max(1, len(raw_text.split())),
            model=self.model,
        )

    def _build_draft_payload(self, user: str) -> DraftAnswerPayload:
        version_match = _REQUESTED_VERSION_RE.search(user)
        as_of_version = (
            html.unescape(version_match.group(1)).strip() if version_match is not None else None
        )
        temporal_intent = "as_of_version" if as_of_version is not None else "current_state"

        draft_match = _DRAFT_BLOCK_RE.search(user)
        if draft_match is not None:
            draft_text = draft_match.group(1).strip()
            sentences = _split_sentences(draft_text)
            return DraftAnswerPayload(
                answer_text=draft_text,
                temporal_intent=temporal_intent,
                as_of_version_id=as_of_version,
                claims=[_to_claim(sent) for sent in sentences],
            )

        question_match = _QUESTION_BLOCK_RE.search(user)
        question = question_match.group(1).strip() if question_match is not None else user
        query_tokens = _content_tokens(question)

        docs = _parse_source_docs(user)
        if not docs:
            return DraftAnswerPayload(
                answer_text="Insufficient verified source documentation to answer this question.",
                temporal_intent=temporal_intent,
                as_of_version_id=as_of_version,
                claims=[],
            )

        scored_docs = sorted(
            enumerate(docs),
            key=lambda item: (-len(_content_tokens(item[1][1]) & query_tokens), item[0]),
        )
        _best_version, best_body = scored_docs[0][1]
        sentences = _split_sentences(best_body)
        if not sentences:
            sentences = [best_body]

        ranked_sentences = sorted(
            enumerate(sentences),
            key=lambda item: (-len(_content_tokens(item[1]) & query_tokens), item[0]),
        )
        selected_indices = sorted(idx for idx, _sent in ranked_sentences[:2])
        selected = [sentences[idx] for idx in selected_indices]
        return DraftAnswerPayload(
            answer_text=" ".join(selected),
            temporal_intent=temporal_intent,
            as_of_version_id=as_of_version,
            claims=[_to_claim(sent) for sent in selected],
        )


def _make_demo_session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _add_section(
    session: Session,
    embedder: EmbeddingProvider,
    *,
    snapshot_id: uuid.UUID,
    source_id: uuid.UUID,
    section_key: str,
    title: str,
    content: str,
    valid_from: datetime,
    valid_until: datetime | None,
    is_current: bool,
) -> Section:
    embedding = embedder.embed_texts([f"{title}\n{content}"])[0]
    section = Section(
        snapshot_id=snapshot_id,
        source_id=source_id,
        section_key=section_key,
        title=title,
        content=content,
        content_hash=compute_content_hash(content),
        embedding=embedding,
        entities=extract_entities(f"{title}\n{content}"),
        valid_from=valid_from,
        valid_until=valid_until,
        is_current=is_current,
    )
    session.add(section)
    session.flush()
    return section


def _add_claim_with_evidence(
    session: Session,
    embedder: EmbeddingProvider,
    *,
    answer_id: uuid.UUID,
    claim_index: int,
    claim_text: str,
    claim_type: str,
    verification_status: str,
    nli_score: float,
    section: Section,
    relation: str = "verified_support",
    nli_label: str = "entailment",
    verifier_model: str = "mock-nli",
    verified_at: datetime,
) -> Claim:
    claim = Claim(
        answer_id=answer_id,
        claim_index=claim_index,
        claim_type=claim_type,
        claim_text=claim_text,
        embedding=embedder.embed_texts([claim_text])[0],
        entities=extract_entities(claim_text),
        verification_status=verification_status,
        nli_score=nli_score,
        verifier_model=verifier_model,
        thresholds_version="v1:s=0.70,c=0.70,u=0.45",
        verified_at=verified_at,
    )
    session.add(claim)
    session.flush()
    session.add(
        ClaimEvidence(
            claim_id=claim.id,
            section_id=section.id,
            section_key=section.section_key,
            source_id=section.source_id,
            relation=relation,
            nli_label=nli_label,
            nli_score=nli_score,
            verifier_model=verifier_model,
            checked_at=verified_at,
        )
    )
    return claim


def _seed_demo_data(session: Session, embedder: EmbeddingProvider) -> None:
    now = datetime.now(UTC)
    t_v1 = now - timedelta(days=45)
    t_v2_pydantic = now - timedelta(hours=18)
    t_v2_fastapi = now - timedelta(hours=8)
    t_v2_nvidia = now - timedelta(hours=3)

    # 1. pydantic/pydantic (auto-repaired breaking API change)
    pydantic_src = Source(
        connector_type="github_docs",
        external_key="pydantic/pydantic",
        display_name="Pydantic Docs",
        sync_interval_minutes=60,
        config_json={"docs_path": "docs"},
        last_synced_at=t_v2_pydantic,
    )
    # 2. fastapi/fastapi (needs_review candidate repair)
    fastapi_src = Source(
        connector_type="github_docs",
        external_key="fastapi/fastapi",
        display_name="FastAPI Docs",
        sync_interval_minutes=60,
        config_json={"docs_path": "docs"},
        last_synced_at=t_v2_fastapi,
    )
    # 3. Wikipedia Nvidia (stale external draft after retroactive restatement)
    nvidia_src = Source(
        connector_type="wikipedia",
        external_key="Nvidia",
        display_name="Nvidia (Wikipedia)",
        sync_interval_minutes=120,
        config_json={},
        last_synced_at=t_v2_nvidia,
    )
    session.add_all([pydantic_src, fastapi_src, nvidia_src])
    session.flush()

    pydantic_v1 = Snapshot(
        source_id=pydantic_src.id,
        version_id="v1.10.15",
        published_at=t_v1,
        ingested_at=t_v1,
        impact_status="completed",
        metadata_json={"release_url": "https://github.com/pydantic/pydantic/releases/tag/v1.10.15"},
    )
    fastapi_v1 = Snapshot(
        source_id=fastapi_src.id,
        version_id="0.99.1",
        published_at=t_v1,
        ingested_at=t_v1,
        impact_status="completed",
        metadata_json={"release_url": "https://github.com/fastapi/fastapi/releases/tag/0.99.1"},
    )
    nvidia_v1 = Snapshot(
        source_id=nvidia_src.id,
        version_id="rev-1254100800",
        published_at=t_v1,
        ingested_at=t_v1,
        impact_status="completed",
        metadata_json={"page_url": "https://en.wikipedia.org/wiki/Nvidia?oldid=1254100800"},
    )
    session.add_all([pydantic_v1, fastapi_v1, nvidia_v1])
    session.flush()

    pydantic_v2 = Snapshot(
        source_id=pydantic_src.id,
        version_id="v2.10.0",
        parent_snapshot_id=pydantic_v1.id,
        published_at=t_v2_pydantic,
        ingested_at=t_v2_pydantic,
        impact_status="completed",
        metadata_json={"release_url": "https://github.com/pydantic/pydantic/releases/tag/v2.10.0"},
    )
    fastapi_v2 = Snapshot(
        source_id=fastapi_src.id,
        version_id="0.115.6",
        parent_snapshot_id=fastapi_v1.id,
        published_at=t_v2_fastapi,
        ingested_at=t_v2_fastapi,
        impact_status="completed",
        metadata_json={"release_url": "https://github.com/fastapi/fastapi/releases/tag/0.115.6"},
    )
    nvidia_v2 = Snapshot(
        source_id=nvidia_src.id,
        version_id="rev-1269400200",
        parent_snapshot_id=nvidia_v1.id,
        published_at=t_v2_nvidia,
        ingested_at=t_v2_nvidia,
        impact_status="completed",
        metadata_json={"page_url": "https://en.wikipedia.org/wiki/Nvidia?oldid=1269400200"},
    )
    session.add_all([pydantic_v2, fastapi_v2, nvidia_v2])
    session.flush()

    pyd_sec_v1 = _add_section(
        session,
        embedder,
        snapshot_id=pydantic_v1.id,
        source_id=pydantic_src.id,
        section_key="docs/usage/validators.md#field-validation",
        title="Validators",
        content=(
            "In Pydantic v1.10.15, define custom field checks with `@validator('email')` "
            "on a `BaseModel` subclass. Model settings are declared using an inner `class Config`."
        ),
        valid_from=t_v1,
        valid_until=t_v2_pydantic,
        is_current=False,
    )
    pyd_sec_v2 = _add_section(
        session,
        embedder,
        snapshot_id=pydantic_v2.id,
        source_id=pydantic_src.id,
        section_key="docs/concepts/validators.md#field-validators",
        title="Field validators",
        content=(
            "In Pydantic v2.10.0, use `@field_validator('email')` stacked above `@classmethod` "
            "to validate individual fields on a `BaseModel` subclass. Model configuration uses "
            "`model_config = ConfigDict(strict=True)` at the class level."
        ),
        valid_from=t_v2_pydantic,
        valid_until=None,
        is_current=True,
    )
    fa_sec_v1 = _add_section(
        session,
        embedder,
        snapshot_id=fastapi_v1.id,
        source_id=fastapi_src.id,
        section_key="docs/tutorial/schema-extra-example.md#body-examples",
        title="Request body examples",
        content=(
            "In FastAPI 0.99.1, pass a mapping of named OpenAPI examples to "
            "`Body(examples={'normal': {'summary': 'Normal item', 'value': {'name': 'Foo'}}})`."
        ),
        valid_from=t_v1,
        valid_until=t_v2_fastapi,
        is_current=False,
    )
    fa_sec_v2 = _add_section(
        session,
        embedder,
        snapshot_id=fastapi_v2.id,
        source_id=fastapi_src.id,
        section_key="docs/tutorial/schema-extra-example.md#body-openapi-examples",
        title="Request body openapi_examples",
        content=(
            "In FastAPI 0.115.6, pass named OpenAPI example mappings using "
            "`Body(openapi_examples={'normal': {'summary': 'Normal item', "
            "'value': {'name': 'Foo'}}})`. For OpenAPI 3.1 JSON Schema examples, "
            "`Body(examples=[{'name': 'Foo'}])` accepts a list of raw example values."
        ),
        valid_from=t_v2_fastapi,
        valid_until=None,
        is_current=True,
    )
    nv_sec_v1 = _add_section(
        session,
        embedder,
        snapshot_id=nvidia_v1.id,
        source_id=nvidia_src.id,
        section_key="Nvidia#finances",
        title="Finances",
        content=(
            "Nvidia reported preliminary fiscal year 2024 revenue of $60.9 billion, "
            "led by Data Center GPU demand for AI training workloads."
        ),
        valid_from=t_v1,
        valid_until=t_v2_nvidia,
        is_current=False,
    )
    nv_sec_v2 = _add_section(
        session,
        embedder,
        snapshot_id=nvidia_v2.id,
        source_id=nvidia_src.id,
        section_key="Nvidia#finances",
        title="Finances",
        content=(
            "Nvidia restated fiscal year 2024 total revenue as $60.922 billion in audited "
            "filings, and reported fiscal year 2025 revenue of $130.5 billion driven by "
            "Blackwell and Hopper data center platforms."
        ),
        valid_from=t_v2_nvidia,
        valid_until=None,
        is_current=True,
    )

    session.add_all(
        [
            SectionDiff(
                source_id=pydantic_src.id,
                from_snapshot_id=pydantic_v1.id,
                to_snapshot_id=pydantic_v2.id,
                diff_type="renamed_modified",
                old_section_ids=[pyd_sec_v1.id],
                new_section_ids=[pyd_sec_v2.id],
                change_classification="breaking_api",
                similarity_score=0.72,
            ),
            SectionDiff(
                source_id=fastapi_src.id,
                from_snapshot_id=fastapi_v1.id,
                to_snapshot_id=fastapi_v2.id,
                diff_type="modified",
                old_section_ids=[fa_sec_v1.id],
                new_section_ids=[fa_sec_v2.id],
                change_classification="deprecation_rename",
                similarity_score=0.81,
            ),
            SectionDiff(
                source_id=nvidia_src.id,
                from_snapshot_id=nvidia_v1.id,
                to_snapshot_id=nvidia_v2.id,
                diff_type="modified",
                old_section_ids=[nv_sec_v1.id],
                new_section_ids=[nv_sec_v2.id],
                change_classification="retroactive_correction",
                similarity_score=0.76,
            ),
        ]
    )

    # Seeded auto-repaired Pydantic Q&A (parent superseded + verified child)
    pyd_old = Answer(
        artifact_type="qa",
        question="How do I validate a field on a Pydantic BaseModel?",
        temporal_intent="current_state",
        as_of_version_id=None,
        answer_text=(
            "Use the `@validator('email')` decorator on a `BaseModel` subclass "
            "to define custom field validation in Pydantic."
        ),
        status="superseded",
        is_auto_repaired=False,
        created_at=t_v1,
        updated_at=t_v2_pydantic,
    )
    session.add(pyd_old)
    session.flush()
    _add_claim_with_evidence(
        session,
        embedder,
        answer_id=pyd_old.id,
        claim_index=0,
        claim_text=(
            "Pydantic defines custom field validation using `@validator('email')` on `BaseModel`."
        ),
        claim_type="code_assertion",
        verification_status="supported",
        nli_score=0.91,
        section=pyd_sec_v1,
        verified_at=t_v1,
    )

    pyd_repaired = Answer(
        artifact_type="qa",
        question="How do I validate a field on a Pydantic BaseModel?",
        temporal_intent="current_state",
        as_of_version_id=None,
        answer_text=(
            "In Pydantic v2.10.0, use `@field_validator('email')` stacked above `@classmethod` "
            "to validate individual fields on a `BaseModel` subclass."
        ),
        status="verified",
        is_auto_repaired=True,
        parent_answer_id=pyd_old.id,
        suppressed_snapshot_id=pydantic_v2.id,
        created_at=t_v2_pydantic,
        updated_at=t_v2_pydantic,
    )
    session.add(pyd_repaired)
    session.flush()
    _add_claim_with_evidence(
        session,
        embedder,
        answer_id=pyd_repaired.id,
        claim_index=0,
        claim_text=(
            "In Pydantic v2.10.0, use `@field_validator('email')` stacked above `@classmethod` "
            "to validate individual fields on a `BaseModel` subclass."
        ),
        claim_type="code_assertion",
        verification_status="supported",
        nli_score=0.94,
        section=pyd_sec_v2,
        verified_at=t_v2_pydantic,
    )
    session.add(
        InvalidationEvent(
            snapshot_id=pydantic_v2.id,
            answer_id=pyd_old.id,
            trigger_type="breaking_api",
            reason=(
                "Pydantic v2.10.0 replaced `@validator` with `@field_validator`; "
                "repaired answer passed Pass 2 NLI verification and symbol checks."
            ),
            old_status="verified",
            new_status="superseded",
            nli_calls_used=2,
            llm_calls_used=1,
            created_at=t_v2_pydantic,
        )
    )

    # Seeded needs_review FastAPI Q&A with candidate repair (examples= -> openapi_examples=)
    fa_old = Answer(
        artifact_type="qa",
        question="How do I declare named OpenAPI request body examples in FastAPI?",
        temporal_intent="current_state",
        as_of_version_id=None,
        answer_text=(
            "Pass a mapping of named OpenAPI examples with `examples=` inside `Body()`, "
            "such as `Body(examples={'normal': {'summary': 'Normal item', "
            "'value': {'name': 'Foo'}}})`."
        ),
        status="needs_review",
        is_auto_repaired=False,
        created_at=t_v1,
        updated_at=t_v2_fastapi,
    )
    session.add(fa_old)
    session.flush()
    _add_claim_with_evidence(
        session,
        embedder,
        answer_id=fa_old.id,
        claim_index=0,
        claim_text=(
            "FastAPI accepts named OpenAPI example mappings via `Body(examples={'normal': ...})`."
        ),
        claim_type="code_assertion",
        verification_status="contradicted",
        nli_score=0.87,
        section=fa_sec_v1,
        verified_at=t_v1,
    )
    session.add(
        CandidateRepair(
            answer_id=fa_old.id,
            snapshot_id=fastapi_v2.id,
            candidate_text=(
                "In FastAPI 0.115.6, pass named OpenAPI example mappings using "
                "`Body(openapi_examples={'normal': {'summary': 'Normal item', "
                "'value': {'name': 'Foo'}}})`. Use `Body(examples=[...])` only for a list "
                "of raw OpenAPI 3.1 JSON Schema examples."
            ),
            failure_reason=(
                "Pass 2 NLI check flagged ambiguity between `Body(examples=[...])` list syntax "
                "and `Body(openapi_examples={...})` mapping syntax."
            ),
            conflicting_section_ids=[fa_sec_v2.id],
            created_at=t_v2_fastapi,
        )
    )
    session.add(
        InvalidationEvent(
            snapshot_id=fastapi_v2.id,
            answer_id=fa_old.id,
            trigger_type="deprecation_rename",
            reason=(
                "FastAPI 0.115.6 moved named OpenAPI example mappings from `examples=` "
                "to `openapi_examples=`."
            ),
            old_status="verified",
            new_status="needs_review",
            nli_calls_used=3,
            llm_calls_used=1,
            created_at=t_v2_fastapi,
        )
    )

    # Seeded stale Wikipedia external draft after retroactive revenue restatement
    nv_draft = Answer(
        artifact_type="external_draft",
        question=None,
        temporal_intent="current_state",
        as_of_version_id=None,
        answer_text=(
            "Release memo: Nvidia reported preliminary fiscal year 2024 revenue of $60.9 billion, "
            "led by Data Center GPU demand for AI training workloads."
        ),
        status="stale",
        is_auto_repaired=False,
        created_at=t_v1,
        updated_at=t_v2_nvidia,
    )
    session.add(nv_draft)
    session.flush()
    _add_claim_with_evidence(
        session,
        embedder,
        answer_id=nv_draft.id,
        claim_index=0,
        claim_text="Nvidia reported preliminary fiscal year 2024 revenue of $60.9 billion.",
        claim_type="verifiable_fact",
        verification_status="contradicted",
        nli_score=0.84,
        section=nv_sec_v1,
        verified_at=t_v1,
    )
    session.add(
        InvalidationEvent(
            snapshot_id=nvidia_v2.id,
            answer_id=nv_draft.id,
            trigger_type="retroactive_correction",
            reason=(
                "Wikipedia revision rev-1269400200 retroactively restated Nvidia fiscal year 2024 "
                "revenue to $60.922 billion; external drafts are marked stale for human update."
            ),
            old_status="verified",
            new_status="stale",
            nli_calls_used=2,
            llm_calls_used=0,
            created_at=t_v2_nvidia,
        )
    )

    # Completed SyncRun entries for SyncHealthBar
    session.add_all(
        [
            SyncRun(
                source_id=pydantic_src.id,
                snapshot_id=pydantic_v2.id,
                stage="ingest",
                status="completed",
                sections_diffed=14,
                candidates_found=0,
                nli_calls=0,
                llm_calls=0,
                duration_ms=412,
                started_at=t_v2_pydantic - timedelta(seconds=8),
                finished_at=t_v2_pydantic - timedelta(seconds=7),
            ),
            SyncRun(
                source_id=pydantic_src.id,
                snapshot_id=pydantic_v2.id,
                stage="impact",
                status="completed",
                sections_diffed=14,
                candidates_found=1,
                nli_calls=2,
                llm_calls=1,
                duration_ms=1285,
                started_at=t_v2_pydantic - timedelta(seconds=7),
                finished_at=t_v2_pydantic - timedelta(seconds=5),
            ),
            SyncRun(
                source_id=fastapi_src.id,
                snapshot_id=fastapi_v2.id,
                stage="ingest",
                status="completed",
                sections_diffed=19,
                candidates_found=0,
                nli_calls=0,
                llm_calls=0,
                duration_ms=528,
                started_at=t_v2_fastapi - timedelta(seconds=9),
                finished_at=t_v2_fastapi - timedelta(seconds=8),
            ),
            SyncRun(
                source_id=fastapi_src.id,
                snapshot_id=fastapi_v2.id,
                stage="impact",
                status="completed",
                sections_diffed=19,
                candidates_found=1,
                nli_calls=3,
                llm_calls=1,
                duration_ms=1640,
                started_at=t_v2_fastapi - timedelta(seconds=8),
                finished_at=t_v2_fastapi - timedelta(seconds=6),
            ),
            SyncRun(
                source_id=nvidia_src.id,
                snapshot_id=nvidia_v2.id,
                stage="ingest",
                status="completed",
                sections_diffed=6,
                candidates_found=0,
                nli_calls=0,
                llm_calls=0,
                duration_ms=340,
                started_at=t_v2_nvidia - timedelta(seconds=5),
                finished_at=t_v2_nvidia - timedelta(seconds=4),
            ),
            SyncRun(
                source_id=nvidia_src.id,
                snapshot_id=nvidia_v2.id,
                stage="impact",
                status="completed",
                sections_diffed=6,
                candidates_found=1,
                nli_calls=2,
                llm_calls=0,
                duration_ms=890,
                started_at=t_v2_nvidia - timedelta(seconds=4),
                finished_at=t_v2_nvidia - timedelta(seconds=3),
            ),
        ]
    )
    session.commit()


def build_demo_app(benchmark_results_path: Path | None = None) -> FastAPI:
    """Build a self-contained, zero-key, zero-Docker TRUTHGRAPH demo FastAPI application."""
    session_factory = _make_demo_session_factory()
    embedder = HashFakeEmbeddingProvider()
    llm_client = DemoLLMClient()
    verifier = MockNLIVerifier()

    with session_factory() as session:
        _seed_demo_data(session, embedder)

    resolved_benchmark_path = (
        benchmark_results_path
        if benchmark_results_path is not None
        else DEFAULT_BENCHMARK_RESULTS_PATH
    )
    demo_app = create_app(
        session_factory=session_factory,
        llm_client=llm_client,
        embedder=embedder,
        verifier=verifier,
        benchmark_results_path=resolved_benchmark_path,
    )

    if (DEFAULT_FRONTEND_DIST_DIR / "index.html").is_file():
        demo_app.mount(
            "/",
            StaticFiles(directory=str(DEFAULT_FRONTEND_DIST_DIR), html=True),
            name="frontend",
        )
    else:

        @demo_app.get("/")
        def demo_root_status() -> dict[str, str]:
            return {
                "status": "ok",
                "mode": "demo",
                "message": "Frontend build not found. Run: cd frontend && npm run build",
            }

    return demo_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the local zero-key TRUTHGRAPH demo server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
    args = parser.parse_args(argv)

    demo_app = build_demo_app()
    print(f"TRUTHGRAPH demo running at http://{args.host}:{args.port}")
    uvicorn.run(demo_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
