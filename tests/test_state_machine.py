import importlib.util
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event, inspect, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from truthgraph.config import Settings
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
from truthgraph.domain.state_machine import (
    ACTIVE_DRIFT_STATUSES,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    AnswerStatus,
    InvalidStateTransitionError,
    transition_answer_status,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MIGRATION_PATH = REPO_ROOT / "alembic" / "versions" / "0001_initial_schema.py"

EXPECTED_TABLES = {
    "sources",
    "snapshots",
    "sync_runs",
    "sections",
    "section_diffs",
    "answers",
    "candidate_repairs",
    "claims",
    "claim_evidence",
    "invalidation_events",
}

EXPECTED_STATES = {
    "verified",
    "verified_override",
    "stale",
    "needs_review",
    "blocked",
    "superseded",
    "archived",
}


def _make_sqlite_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn, _connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def test_answer_status_enum_matches_spec():
    assert {status.value for status in AnswerStatus} == EXPECTED_STATES
    assert ACTIVE_DRIFT_STATUSES == frozenset(
        {AnswerStatus.VERIFIED, AnswerStatus.VERIFIED_OVERRIDE}
    )
    assert TERMINAL_STATUSES == frozenset({AnswerStatus.SUPERSEDED, AnswerStatus.ARCHIVED})


@pytest.mark.parametrize(
    ("current", "target"),
    [
        # verified
        (AnswerStatus.VERIFIED, AnswerStatus.STALE),
        (AnswerStatus.VERIFIED, AnswerStatus.NEEDS_REVIEW),
        (AnswerStatus.VERIFIED, AnswerStatus.SUPERSEDED),
        (AnswerStatus.VERIFIED, AnswerStatus.ARCHIVED),
        # verified_override
        (AnswerStatus.VERIFIED_OVERRIDE, AnswerStatus.STALE),
        (AnswerStatus.VERIFIED_OVERRIDE, AnswerStatus.NEEDS_REVIEW),
        (AnswerStatus.VERIFIED_OVERRIDE, AnswerStatus.SUPERSEDED),
        (AnswerStatus.VERIFIED_OVERRIDE, AnswerStatus.ARCHIVED),
        # stale
        (AnswerStatus.STALE, AnswerStatus.SUPERSEDED),
        (AnswerStatus.STALE, AnswerStatus.NEEDS_REVIEW),
        (AnswerStatus.STALE, AnswerStatus.ARCHIVED),
        # needs_review
        (AnswerStatus.NEEDS_REVIEW, AnswerStatus.VERIFIED_OVERRIDE),
        (AnswerStatus.NEEDS_REVIEW, AnswerStatus.SUPERSEDED),
        (AnswerStatus.NEEDS_REVIEW, AnswerStatus.ARCHIVED),
        # blocked
        (AnswerStatus.BLOCKED, AnswerStatus.ARCHIVED),
    ],
)
def test_allowed_transitions(current: AnswerStatus, target: AnswerStatus):
    assert transition_answer_status(current, target) is target


@pytest.mark.parametrize("terminal", [AnswerStatus.SUPERSEDED, AnswerStatus.ARCHIVED])
@pytest.mark.parametrize("target", list(AnswerStatus))
def test_terminal_states_reject_all_outgoing_transitions(
    terminal: AnswerStatus, target: AnswerStatus
):
    with pytest.raises(InvalidStateTransitionError) as exc_info:
        transition_answer_status(terminal, target)
    assert exc_info.value.current is terminal
    assert exc_info.value.target is target


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (AnswerStatus.BLOCKED, AnswerStatus.VERIFIED),
        (AnswerStatus.BLOCKED, AnswerStatus.VERIFIED_OVERRIDE),
        (AnswerStatus.BLOCKED, AnswerStatus.STALE),
        (AnswerStatus.BLOCKED, AnswerStatus.NEEDS_REVIEW),
        (AnswerStatus.BLOCKED, AnswerStatus.SUPERSEDED),
        (AnswerStatus.STALE, AnswerStatus.VERIFIED),
        (AnswerStatus.STALE, AnswerStatus.VERIFIED_OVERRIDE),
        (AnswerStatus.STALE, AnswerStatus.BLOCKED),
        (AnswerStatus.NEEDS_REVIEW, AnswerStatus.VERIFIED),
        (AnswerStatus.NEEDS_REVIEW, AnswerStatus.STALE),
        (AnswerStatus.NEEDS_REVIEW, AnswerStatus.BLOCKED),
        (AnswerStatus.VERIFIED, AnswerStatus.VERIFIED),
        (AnswerStatus.VERIFIED, AnswerStatus.VERIFIED_OVERRIDE),
        (AnswerStatus.VERIFIED, AnswerStatus.BLOCKED),
        (AnswerStatus.VERIFIED_OVERRIDE, AnswerStatus.VERIFIED),
        (AnswerStatus.VERIFIED_OVERRIDE, AnswerStatus.BLOCKED),
    ],
)
def test_disallowed_jumps_raise(current: AnswerStatus, target: AnswerStatus):
    with pytest.raises(InvalidStateTransitionError):
        transition_answer_status(current, target)


def test_allowed_transitions_table_covers_every_state():
    assert set(ALLOWED_TRANSITIONS.keys()) == set(AnswerStatus)
    for terminal in TERMINAL_STATUSES:
        assert ALLOWED_TRANSITIONS[terminal] == frozenset()


def test_settings_defaults_and_secret_redaction():
    settings = Settings(_env_file=None, gemini_api_key="super-secret-gemini-key")
    assert settings.llm_provider == "gemini"
    assert settings.nli_model_name == "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    assert settings.embedding_model_name == "BAAI/bge-small-en-v1.5"
    assert settings.t_support == 0.75
    assert settings.t_contradict == 0.70
    assert settings.t_uncertain == 0.45
    assert settings.t_claim_match == 0.75
    assert "super-secret-gemini-key" not in repr(settings)
    assert "super-secret-gemini-key" not in str(settings)
    assert settings.gemini_api_key == "super-secret-gemini-key"


def test_sqlite_metadata_create_all_and_constraints():
    engine = _make_sqlite_engine()
    Base.metadata.create_all(engine)

    inspector = inspect(engine)
    assert EXPECTED_TABLES.issubset(set(inspector.get_table_names()))

    from datetime import UTC, datetime

    now = datetime.now(UTC)
    with Session(engine) as session:
        source = Source(
            connector_type="github_docs",
            external_key="pydantic/pydantic",
            display_name="Pydantic",
            sync_interval_minutes=60,
            config_json={"repo": "pydantic/pydantic"},
        )
        session.add(source)
        session.flush()

        snap1 = Snapshot(
            source_id=source.id,
            version_id="v2.10.0",
            published_at=now,
            ingested_at=now,
            impact_status="pending",
            metadata_json={},
        )
        session.add(snap1)
        session.flush()

        # Verify UNIQUE (source_id, version_id)
        dup_snap = Snapshot(
            source_id=source.id,
            version_id="v2.10.0",
            published_at=now,
            ingested_at=now,
            impact_status="pending",
            metadata_json={},
        )
        session.add(dup_snap)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        # Verify answers.status has no default (fail-closed: caller must supply status)
        omitted_status_answer = Answer(
            artifact_type="qa",
            question="Q?",
            temporal_intent="current_state",
            answer_text="A.",
        )
        session.add(omitted_status_answer)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        # Verify 7-state CHECK constraint on answers.status
        bad_answer = Answer(
            artifact_type="qa",
            question="Q?",
            temporal_intent="current_state",
            answer_text="A.",
            status="invalid_status",
        )
        session.add(bad_answer)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        # Verify round-trip for custom TypeDecorators (arrays, embedding vector, tsv)
        source = Source(
            connector_type="github_docs",
            external_key="fastapi/fastapi",
            display_name="FastAPI",
        )
        session.add(source)
        session.flush()

        snap = Snapshot(
            source_id=source.id,
            version_id="0.115.0",
            published_at=now,
            ingested_at=now,
        )
        session.add(snap)
        session.flush()

        embedding = [0.01] * 384
        section = Section(
            snapshot_id=snap.id,
            source_id=source.id,
            section_key="docs/tutorial.md#intro",
            title="Intro",
            content="FastAPI uses Pydantic Field.",
            content_hash="a" * 64,
            tsv="fastapi pydantic field",
            embedding=embedding,
            entities=["FastAPI", "Pydantic", "Field"],
            valid_from=now,
            is_current=True,
        )
        session.add(section)
        session.flush()

        diff = SectionDiff(
            source_id=source.id,
            from_snapshot_id=None,
            to_snapshot_id=snap.id,
            diff_type="added",
            old_section_ids=[],
            new_section_ids=[section.id],
            similarity_score=None,
        )
        session.add(diff)

        answer = Answer(
            artifact_type="qa",
            question="What does FastAPI use?",
            temporal_intent="current_state",
            answer_text="FastAPI uses Pydantic.",
            status=AnswerStatus.VERIFIED.value,
        )
        session.add(answer)
        session.flush()

        claim = Claim(
            answer_id=answer.id,
            claim_index=0,
            claim_type="verifiable_fact",
            claim_text="FastAPI uses Pydantic.",
            embedding=embedding,
            entities=["FastAPI", "Pydantic"],
            verification_status="supported",
            nli_score=0.92,
            verifier_model="mock-nli",
            thresholds_version="v1",
        )
        session.add(claim)
        session.flush()

        evidence = ClaimEvidence(
            claim_id=claim.id,
            section_id=section.id,
            section_key=section.section_key,
            source_id=source.id,
            relation="verified_support",
            nli_label="entailment",
            nli_score=0.92,
            verifier_model="mock-nli",
        )
        repair = CandidateRepair(
            answer_id=answer.id,
            snapshot_id=snap.id,
            candidate_text="Updated answer.",
            failure_reason="conflict",
            conflicting_section_ids=[section.id],
        )
        event_row = InvalidationEvent(
            snapshot_id=snap.id,
            answer_id=answer.id,
            trigger_type="section_modified",
            reason="Section updated.",
            old_status="verified",
            new_status="stale",
        )
        sync_run = SyncRun(
            source_id=source.id,
            snapshot_id=snap.id,
            stage="ingest",
            status="completed",
        )
        session.add_all([evidence, repair, event_row, sync_run])
        session.flush()
        section_id = section.id
        diff_id = diff.id
        repair_id = repair.id
        session.commit()
        session.expire_all()

        loaded_section_ids = session.execute(text("SELECT id FROM sections")).all()
        assert len(loaded_section_ids) == 1
        reloaded_section = session.get(Section, section_id)
        reloaded_diff = session.get(SectionDiff, diff_id)
        reloaded_repair = session.get(CandidateRepair, repair_id)
        assert reloaded_section is not None
        assert reloaded_diff is not None
        assert reloaded_repair is not None
        assert reloaded_section.entities == ["FastAPI", "Pydantic", "Field"]
        assert reloaded_section.embedding == embedding
        assert reloaded_section.tsv == "fastapi pydantic field"
        assert reloaded_diff.new_section_ids == [section_id]
        assert reloaded_repair.conflicting_section_ids == [section_id]


def test_initial_alembic_migration_loads_and_emits_postgres_ddl(capsys):
    assert MIGRATION_PATH.exists()

    spec = importlib.util.spec_from_file_location("migration_0001", MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "0001_initial_schema"
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)

    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    alembic_cfg.set_main_option(
        "sqlalchemy.url",
        "postgresql+psycopg://truthgraph:truthgraph@localhost:5432/truthgraph",
    )
    command.upgrade(alembic_cfg, "head", sql=True)
    sql_out = capsys.readouterr().out
    sql_lower = sql_out.lower()

    assert "create extension if not exists vector" in sql_lower
    for table in EXPECTED_TABLES:
        assert f"create table {table}" in sql_lower
    for state in EXPECTED_STATES:
        assert f"'{state}'" in sql_lower
    assert "unique (source_id, version_id)" in sql_lower
    assert "status varchar(32) not null," in sql_lower
    assert "default 'verified'" not in sql_lower
    assert "vector(384)" in sql_lower
    assert "tsvector" in sql_lower
    assert "using gin (tsv)" in sql_lower
    assert "using gin (entities)" in sql_lower
    assert "using hnsw (embedding vector_cosine_ops)" in sql_lower
    # Two HNSW indexes: sections.embedding and claims.embedding
    assert sql_lower.count("using hnsw (embedding vector_cosine_ops)") == 2
    # Three GIN indexes: sections.tsv, sections.entities, claims.entities
    assert sql_lower.count("using gin (") == 3

    command.downgrade(alembic_cfg, "0001_initial_schema:base", sql=True)
    downgrade_sql = capsys.readouterr().out.lower()
    for table in EXPECTED_TABLES:
        assert f"drop table {table}" in downgrade_sql


def test_typedecorator_comparators_compile_for_postgres():
    assert hasattr(Section.embedding, "cosine_distance")
    assert hasattr(Claim.embedding, "cosine_distance")
    assert hasattr(Claim.entities, "overlap")
    assert hasattr(Section.entities, "overlap")

    pg_dialect = postgresql.dialect()
    query_vec = [0.25] * 384

    vec_stmt = select(Section.id).order_by(Section.embedding.cosine_distance(query_vec))
    vec_sql = str(vec_stmt.compile(dialect=pg_dialect))
    assert "sections.embedding <=> " in vec_sql

    claim_vec_stmt = select(Claim.id).where(Claim.embedding.cosine_distance(query_vec) < 0.25)
    claim_vec_sql = str(claim_vec_stmt.compile(dialect=pg_dialect))
    assert "(claims.embedding <=> " in claim_vec_sql

    overlap_stmt = select(Claim.id).where(Claim.entities.overlap(["FastAPI"]))
    overlap_sql = str(overlap_stmt.compile(dialect=pg_dialect))
    assert "claims.entities && " in overlap_sql

    overlap_col_stmt = select(Claim.id).where(Claim.entities.overlap(Section.entities))
    overlap_col_sql = str(overlap_col_stmt.compile(dialect=pg_dialect))
    assert "claims.entities && sections.entities" in overlap_col_sql

    # Also verify bindparam types resolve cleanly to Vector(384) and ARRAY(Text) on PostgreSQL
    vec_compiled = vec_stmt.compile(dialect=pg_dialect)
    assert len(vec_compiled.params) == 1
    vec_param_name = next(iter(vec_compiled.binds))
    assert vec_compiled.binds[vec_param_name].type.compile(dialect=pg_dialect) == "VECTOR(384)"

    overlap_compiled = overlap_stmt.compile(dialect=pg_dialect)
    assert len(overlap_compiled.params) == 1
    overlap_param_name = next(iter(overlap_compiled.binds))
    assert overlap_compiled.binds[overlap_param_name].type.compile(dialect=pg_dialect) == "TEXT[]"
