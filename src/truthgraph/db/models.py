from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql.operators import OVERLAP
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql.elements import ColumnElement

from truthgraph.db.session import Base

EMBEDDING_DIM = 384

ANSWER_STATUS_CHECK = (
    "status IN ('verified', 'verified_override', 'stale', "
    "'needs_review', 'blocked', 'superseded', 'archived')"
)
IMPACT_STATUS_CHECK = "impact_status IN ('pending', 'running', 'completed', 'failed')"
DIFF_TYPE_CHECK = (
    "diff_type IN ('added', 'modified', 'moved', 'renamed_modified', "
    "'split', 'merged', 'removed', 'noise')"
)
ARTIFACT_TYPE_CHECK = "artifact_type IN ('qa', 'external_draft')"
TEMPORAL_INTENT_CHECK = "temporal_intent IN ('current_state', 'as_of_version', 'historical')"
CLAIM_TYPE_CHECK = "claim_type IN ('verifiable_fact', 'code_assertion', 'non_verifiable')"
CLAIM_EVIDENCE_RELATION_CHECK = (
    "relation IN ('verified_support', 'recheck_support', 'recheck_contradiction', 'human_override')"
)

JSONDictType = JSON().with_variant(postgresql.JSONB(astext_type=Text()), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(UTC)


class StringArrayType(TypeDecorator[list[str]]):
    """ARRAY(Text) on PostgreSQL, JSON list on SQLite."""

    impl = JSON
    cache_ok = True

    class comparator_factory(TypeDecorator.Comparator[list[str]]):
        def overlap(self, other: Any) -> ColumnElement[bool]:
            """Match rows sharing at least one array element (PostgreSQL `&&`)."""
            return self.operate(OVERLAP, other, result_type=Boolean)

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.ARRAY(Text()))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: list[str] | None, dialect: Dialect) -> list[str] | None:
        if value is None:
            return None
        return [str(item) for item in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[str] | None:
        if value is None:
            return None
        return [str(item) for item in value]


class UUIDArrayType(TypeDecorator[list[uuid.UUID]]):
    """ARRAY(UUID) on PostgreSQL, JSON list of UUID strings on SQLite."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.ARRAY(postgresql.UUID(as_uuid=True)))
        return dialect.type_descriptor(JSON())

    def process_bind_param(
        self, value: list[uuid.UUID] | None, dialect: Dialect
    ) -> list[Any] | None:
        if value is None:
            return None
        if dialect.name == "postgresql":
            return [item if isinstance(item, uuid.UUID) else uuid.UUID(str(item)) for item in value]
        return [str(item) for item in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[uuid.UUID] | None:
        if value is None:
            return None
        return [item if isinstance(item, uuid.UUID) else uuid.UUID(str(item)) for item in value]


class EmbeddingVectorType(TypeDecorator[list[float]]):
    """pgvector Vector(dim) on PostgreSQL, JSON list of floats on SQLite."""

    impl = JSON(none_as_null=True)
    cache_ok = True

    class comparator_factory(TypeDecorator.Comparator[list[float]]):
        def cosine_distance(self, other: Any) -> ColumnElement[float]:
            """Compute pgvector cosine distance (PostgreSQL `<=>`)."""
            return self.op("<=>", return_type=Float)(other)

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON(none_as_null=True))

    def process_bind_param(self, value: list[float] | None, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        return [float(x) for x in value]

    def process_result_value(self, value: Any, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        return [float(x) for x in value]


class TSVectorType(TypeDecorator[str]):
    """Native TSVECTOR on PostgreSQL, TEXT on SQLite."""

    impl = Text
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(postgresql.TSVECTOR())
        return dialect.type_descriptor(Text())


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    connector_type: Mapped[str] = mapped_column(String(64), nullable=False)
    external_key: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    sync_interval_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=60)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSONDictType, nullable=False, default=dict)
    last_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Snapshot(Base):
    __tablename__ = "snapshots"
    __table_args__ = (
        UniqueConstraint("source_id", "version_id", name="uq_snapshots_source_version"),
        CheckConstraint(IMPACT_STATUS_CHECK, name="ck_snapshots_impact_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[str] = mapped_column(String(255), nullable=False)
    parent_snapshot_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="SET NULL"), nullable=True
    )
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    impact_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONDictType, nullable=False, default=dict
    )


class SyncRun(Base):
    __tablename__ = "sync_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    snapshot_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="SET NULL"), nullable=True
    )
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    sections_diffed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    candidates_found: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    nli_calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    llm_calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Section(Base):
    __tablename__ = "sections"
    __table_args__ = (
        Index("ix_sections_source_current", "source_id", "is_current"),
        Index("ix_sections_snapshot_key", "snapshot_id", "section_key"),
        Index("ix_sections_tsv_gin", "tsv", postgresql_using="gin"),
        Index("ix_sections_entities_gin", "entities", postgresql_using="gin"),
        Index(
            "ix_sections_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="CASCADE"), nullable=False
    )
    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    section_key: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    tsv: Mapped[str | None] = mapped_column(TSVectorType(), nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(
        EmbeddingVectorType(EMBEDDING_DIM), nullable=True
    )
    entities: Mapped[list[str]] = mapped_column(StringArrayType(), nullable=False, default=list)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class SectionDiff(Base):
    __tablename__ = "section_diffs"
    __table_args__ = (CheckConstraint(DIFF_TYPE_CHECK, name="ck_section_diffs_diff_type"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    from_snapshot_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="SET NULL"), nullable=True
    )
    to_snapshot_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="CASCADE"), nullable=False
    )
    diff_type: Mapped[str] = mapped_column(String(32), nullable=False)
    old_section_ids: Mapped[list[uuid.UUID]] = mapped_column(
        UUIDArrayType(), nullable=False, default=list
    )
    new_section_ids: Mapped[list[uuid.UUID]] = mapped_column(
        UUIDArrayType(), nullable=False, default=list
    )
    change_classification: Mapped[str | None] = mapped_column(String(64), nullable=True)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)


class Answer(Base):
    __tablename__ = "answers"
    __table_args__ = (
        CheckConstraint(ANSWER_STATUS_CHECK, name="ck_answers_status"),
        CheckConstraint(ARTIFACT_TYPE_CHECK, name="ck_answers_artifact_type"),
        CheckConstraint(TEMPORAL_INTENT_CHECK, name="ck_answers_temporal_intent"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    artifact_type: Mapped[str] = mapped_column(String(32), nullable=False)
    question: Mapped[str | None] = mapped_column(Text, nullable=True)
    temporal_intent: Mapped[str] = mapped_column(
        String(32), nullable=False, default="current_state"
    )
    as_of_version_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    answer_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    is_auto_repaired: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    parent_answer_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("answers.id", ondelete="SET NULL"), nullable=True
    )
    suppressed_snapshot_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )


class CandidateRepair(Base):
    __tablename__ = "candidate_repairs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    answer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("answers.id", ondelete="CASCADE"), nullable=False
    )
    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="CASCADE"), nullable=False
    )
    candidate_text: Mapped[str] = mapped_column(Text, nullable=False)
    failure_reason: Mapped[str] = mapped_column(Text, nullable=False)
    conflicting_section_ids: Mapped[list[uuid.UUID]] = mapped_column(
        UUIDArrayType(), nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class Claim(Base):
    __tablename__ = "claims"
    __table_args__ = (
        CheckConstraint(CLAIM_TYPE_CHECK, name="ck_claims_claim_type"),
        Index("ix_claims_entities_gin", "entities", postgresql_using="gin"),
        Index(
            "ix_claims_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    answer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("answers.id", ondelete="CASCADE"), nullable=False
    )
    claim_index: Mapped[int] = mapped_column(Integer, nullable=False)
    claim_type: Mapped[str] = mapped_column(String(32), nullable=False)
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        EmbeddingVectorType(EMBEDDING_DIM), nullable=True
    )
    entities: Mapped[list[str]] = mapped_column(StringArrayType(), nullable=False, default=list)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False)
    nli_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    verifier_model: Mapped[str] = mapped_column(String(255), nullable=False)
    thresholds_version: Mapped[str] = mapped_column(String(64), nullable=False)
    verified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class ClaimEvidence(Base):
    __tablename__ = "claim_evidence"
    __table_args__ = (
        CheckConstraint(CLAIM_EVIDENCE_RELATION_CHECK, name="ck_claim_evidence_relation"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    claim_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("claims.id", ondelete="CASCADE"), nullable=False
    )
    section_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sections.id", ondelete="RESTRICT"), nullable=False
    )
    section_key: Mapped[str] = mapped_column(String(512), nullable=False)
    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    relation: Mapped[str] = mapped_column(String(32), nullable=False)
    nli_label: Mapped[str] = mapped_column(String(32), nullable=False)
    nli_score: Mapped[float] = mapped_column(Float, nullable=False)
    verifier_model: Mapped[str] = mapped_column(String(255), nullable=False)
    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class InvalidationEvent(Base):
    __tablename__ = "invalidation_events"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("snapshots.id", ondelete="CASCADE"), nullable=False
    )
    answer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("answers.id", ondelete="CASCADE"), nullable=False
    )
    trigger_type: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    old_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    nli_calls_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    llm_calls_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
