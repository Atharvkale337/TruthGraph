from __future__ import annotations

import math
import sys
import types
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from truthgraph.connectors.base import NormalizedSection, SnapshotPayload
from truthgraph.db.models import (
    EMBEDDING_DIM,
    Answer,
    Claim,
    ClaimEvidence,
    Section,
    SectionDiff,
    Snapshot,
    Source,
    SyncRun,
)
from truthgraph.db.session import Base
from truthgraph.domain.state_machine import AnswerStatus
from truthgraph.ingestion.service import (
    InProcessLockProvider,
    SyncResult,
    _build_tsv_value,
    prune_unreferenced_embeddings,
    sync_source,
)
from truthgraph.ml.embeddings import (
    BGEEmbeddingProvider,
    EmbeddingProvider,
    HashFakeEmbeddingProvider,
)


class StubConnector:
    def __init__(self, payloads: dict[str | None, SnapshotPayload] | Exception) -> None:
        self._payloads = payloads
        self.calls: list[str | None] = []

    def fetch_snapshot(self, version_id: str | None = None) -> SnapshotPayload:
        self.calls.append(version_id)
        if isinstance(self._payloads, Exception):
            raise self._payloads
        if version_id in self._payloads:
            return self._payloads[version_id]
        if None in self._payloads:
            return self._payloads[None]
        raise KeyError(f"Unexpected version_id: {version_id}")


class CountingEmbedder:
    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self.call_count = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        return self._inner.embed_texts(texts)


class WrongCountEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * EMBEDDING_DIM] if not texts else []


def _make_sqlite_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return engine


def _make_source(
    session: Session,
    external_key: str = "pydantic/pydantic",
    display_name: str = "Pydantic",
) -> Source:
    source = Source(
        connector_type="github_docs",
        external_key=external_key,
        display_name=display_name,
    )
    session.add(source)
    session.commit()
    return source


def _make_section(key: str, title: str, content: str) -> NormalizedSection:
    return NormalizedSection(
        section_key=key,
        title=title,
        content=content,
        url=f"https://example.com/{key}",
    )


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    return float((va @ vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def test_hash_fake_embedding_provider_deterministic_unit_vectors():
    provider = HashFakeEmbeddingProvider()
    assert isinstance(provider, EmbeddingProvider)
    assert provider.embed_texts([]) == []

    texts = [
        "FastAPI uses Pydantic BaseModel validation.",
        "FastAPI uses Pydantic BaseModel validation.",
        "FastAPI validates schemas with Pydantic BaseModel.",
        "Unrelated culinary recipe for sourdough bread starter.",
        "",
    ]
    vectors = provider.embed_texts(texts)
    assert len(vectors) == len(texts)
    for vec in vectors:
        assert len(vec) == EMBEDDING_DIM
        assert math.isclose(math.sqrt(sum(x * x for x in vec)), 1.0, abs_tol=1e-6)

    assert vectors[0] == vectors[1]
    assert _cosine(vectors[0], vectors[2]) > _cosine(vectors[0], vectors[3])
    assert provider.embed_texts([""])[0] == vectors[4]


def test_bge_embedding_provider_lazy_import_error_message():
    with patch.dict(sys.modules, {"sentence_transformers": None}):
        with pytest.raises(ImportError, match=r"pip install -e '\.\[ml\]'"):
            BGEEmbeddingProvider()


def test_bge_embedding_provider_uses_sentence_transformers_when_installed():
    created_models: list[str] = []
    encode_calls: list[tuple[list[str], bool]] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            created_models.append(model_name)

        def encode(self, texts: list[str], normalize_embeddings: bool = False) -> np.ndarray:
            encode_calls.append((list(texts), normalize_embeddings))
            return np.full((len(texts), EMBEDDING_DIM), 0.1, dtype=np.float32)

    fake_module = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
    with patch.dict(sys.modules, {"sentence_transformers": fake_module}):
        provider = BGEEmbeddingProvider()
        assert provider.embed_texts([]) == []
        assert created_models == []

        vectors = provider.embed_texts(["hello world", "second text"])

    assert created_models == ["BAAI/bge-small-en-v1.5"]
    assert encode_calls == [(["hello world", "second text"], True)]
    assert len(vectors) == 2
    assert len(vectors[0]) == EMBEDDING_DIM
    assert isinstance(vectors[0], list)
    assert isinstance(vectors[0][0], float)


def test_first_sync_inserts_snapshot_sections_and_sync_run():
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider()
    published = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    payload = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.10.0",
        published_at=published,
        sections=[
            _make_section(
                "docs/validators.md#field-validator",
                "Field Validators",
                "Use `@field_validator` with Pydantic `BaseModel` in v2.10.0.",
            ),
            _make_section(
                "docs/config.md#settings",
                "Settings",
                "Pass `--strict` to enable strict validation mode.",
            ),
        ],
        metadata={"release_url": "https://github.com/pydantic/pydantic/releases/tag/v2.10.0"},
    )
    connector = StubConnector({None: payload})

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()

        result = sync_source(session, source, connector, embedder, lock_provider=lock)

        assert isinstance(result, SyncResult)
        assert result.status == "synced"
        assert result.snapshot_id is not None
        assert result.diffs_created == 0

        snapshots = session.scalars(select(Snapshot)).all()
        assert len(snapshots) == 1
        snap = snapshots[0]
        assert snap.id == result.snapshot_id
        assert snap.parent_snapshot_id is None
        assert snap.version_id == "v2.10.0"
        assert snap.impact_status == "pending"
        assert snap.metadata_json == payload.metadata

        sections = session.scalars(select(Section).order_by(Section.section_key)).all()
        assert len(sections) == 2
        for sec in sections:
            assert sec.is_current is True
            assert sec.valid_until is None
            assert sec.embedding is not None
            assert len(sec.embedding) == EMBEDDING_DIM
            assert sec.tsv is not None
            assert sec.title.lower() in sec.tsv
            assert len(sec.content_hash) == 64

        validators_sec = sections[1]
        assert "@field_validator" in validators_sec.entities
        assert "BaseModel" in validators_sec.entities
        assert "v2.10.0" in validators_sec.entities

        diffs = session.scalars(select(SectionDiff)).all()
        assert diffs == []

        sync_runs = session.scalars(select(SyncRun)).all()
        assert len(sync_runs) == 1
        run = sync_runs[0]
        assert run.source_id == source.id
        assert run.snapshot_id == snap.id
        assert run.stage == "ingest"
        assert run.status == "completed"
        assert run.sections_diffed == 0
        assert run.nli_calls == 0
        assert run.llm_calls == 0
        assert run.error_message is None
        assert run.finished_at is not None

        reloaded_source = session.get(Source, source.id)
        assert reloaded_source is not None
        assert reloaded_source.last_synced_at is not None
        assert source.last_synced_at is not None


def test_second_sync_atomically_swaps_is_current_and_emits_diffs():
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider()
    t0 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    t1 = datetime(2026, 2, 10, 12, 0, tzinfo=UTC)

    p1 = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.10.0",
        published_at=t0,
        sections=[
            _make_section("docs/keep.md#keep", "Keep", "Unchanged documentation paragraph."),
            _make_section("docs/mod.md#mod", "Mod", "Default timeout is 30 seconds."),
            _make_section("docs/old.md#moved", "Moved", "Exact text that relocates to new path."),
            _make_section("docs/del.md#del", "Removed", "Legacy API removed in next release."),
        ],
    )
    p2 = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.11.0",
        published_at=t1,
        sections=[
            _make_section("docs/keep.md#keep", "Keep", "Unchanged documentation paragraph."),
            _make_section("docs/mod.md#mod", "Mod", "Default timeout is 60 seconds."),
            _make_section(
                "docs/new_path.md#moved",
                "Moved",
                "Exact text that relocates to new path.",
            ),
            _make_section("docs/add.md#add", "Added", "Brand new streaming parser documentation."),
        ],
    )
    connector = StubConnector({"v2.10.0": p1, "v2.11.0": p2})

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()

        r1 = sync_source(session, source, connector, embedder, "v2.10.0", lock_provider=lock)
        assert r1.status == "synced"
        assert r1.snapshot_id is not None

        r2 = sync_source(session, source, connector, embedder, "v2.11.0", lock_provider=lock)
        assert r2.status == "synced"
        assert r2.snapshot_id is not None
        assert r2.diffs_created == 4

        snap2 = session.get(Snapshot, r2.snapshot_id)
        assert snap2 is not None
        assert snap2.parent_snapshot_id == r1.snapshot_id
        assert snap2.impact_status == "pending"

        old_sections = {
            sec.section_key: sec
            for sec in session.scalars(
                select(Section).where(Section.snapshot_id == r1.snapshot_id)
            ).all()
        }
        new_sections = {
            sec.section_key: sec
            for sec in session.scalars(
                select(Section).where(Section.snapshot_id == r2.snapshot_id)
            ).all()
        }

        assert all(sec.is_current is False for sec in old_sections.values())
        assert all(
            sec.valid_until is not None and sec.valid_until.replace(tzinfo=UTC) == t1
            for sec in old_sections.values()
        )
        assert all(sec.is_current is True for sec in new_sections.values())
        assert all(sec.valid_until is None for sec in new_sections.values())

        diffs = session.scalars(
            select(SectionDiff).where(SectionDiff.to_snapshot_id == r2.snapshot_id)
        ).all()
        diffs_by_type = {d.diff_type: d for d in diffs}
        assert set(diffs_by_type) == {"modified", "moved", "removed", "added"}
        assert diffs_by_type["modified"].from_snapshot_id == r1.snapshot_id
        assert diffs_by_type["modified"].old_section_ids == [old_sections["docs/mod.md#mod"].id]
        assert diffs_by_type["modified"].new_section_ids == [new_sections["docs/mod.md#mod"].id]
        assert diffs_by_type["moved"].old_section_ids == [old_sections["docs/old.md#moved"].id]
        assert diffs_by_type["moved"].new_section_ids == [new_sections["docs/new_path.md#moved"].id]
        assert diffs_by_type["removed"].old_section_ids == [old_sections["docs/del.md#del"].id]
        assert diffs_by_type["removed"].new_section_ids == []
        assert diffs_by_type["added"].old_section_ids == []
        assert diffs_by_type["added"].new_section_ids == [new_sections["docs/add.md#add"].id]

        latest_run = session.scalars(
            select(SyncRun).where(SyncRun.snapshot_id == r2.snapshot_id)
        ).one()
        assert latest_run.status == "completed"
        assert latest_run.sections_diffed == 4


def test_resync_same_version_is_idempotent():
    engine = _make_sqlite_engine()
    embedder = CountingEmbedder(HashFakeEmbeddingProvider())
    payload = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.10.0",
        published_at=datetime(2026, 1, 10, 12, 0, tzinfo=UTC),
        sections=[_make_section("docs/a.md#a", "A", "Some docs text.")],
    )
    connector = StubConnector({None: payload, "v2.10.0": payload})

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()

        r1 = sync_source(session, source, connector, embedder, "v2.10.0", lock_provider=lock)
        assert r1.status == "synced"
        assert embedder.call_count == 1
        assert len(connector.calls) == 1

        # Explicit version_id short-circuits before connector and embedder calls.
        r2 = sync_source(session, source, connector, embedder, "v2.10.0", lock_provider=lock)
        assert r2 == SyncResult(
            snapshot_id=r1.snapshot_id, status="already_exists", diffs_created=0
        )
        assert len(connector.calls) == 1
        assert embedder.call_count == 1

        # version_id=None checks payload.version_id after fetch and skips embedding/writes.
        r3 = sync_source(session, source, connector, embedder, None, lock_provider=lock)
        assert r3 == SyncResult(
            snapshot_id=r1.snapshot_id, status="already_exists", diffs_created=0
        )
        assert len(connector.calls) == 2
        assert embedder.call_count == 1

        assert len(session.scalars(select(Snapshot)).all()) == 1
        assert len(session.scalars(select(Section)).all()) == 1
        assert len(session.scalars(select(SectionDiff)).all()) == 0
        assert len(session.scalars(select(SyncRun)).all()) == 1


def test_advisory_lock_contention_skips_without_db_writes():
    engine = _make_sqlite_engine()
    embedder = CountingEmbedder(HashFakeEmbeddingProvider())
    payload = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.10.0",
        published_at=datetime(2026, 1, 10, 12, 0, tzinfo=UTC),
        sections=[_make_section("docs/a.md#a", "A", "Some docs text.")],
    )
    connector = StubConnector({None: payload})

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()
        assert lock.try_acquire(source.external_key) is True

        result = sync_source(session, source, connector, embedder, lock_provider=lock)

        assert result == SyncResult(snapshot_id=None, status="locked_skipped", diffs_created=0)
        assert connector.calls == []
        assert embedder.call_count == 0
        assert session.scalars(select(Snapshot)).all() == []
        assert session.scalars(select(Section)).all() == []
        assert session.scalars(select(SyncRun)).all() == []
        # Caller's held lock must not have been released by skipped sync.
        assert lock.try_acquire(source.external_key) is False
        lock.release(source.external_key)


def test_failed_fetch_records_failed_sync_run_and_releases_lock():
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider()
    connector = StubConnector(RuntimeError("upstream 503"))

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()

        result = sync_source(session, source, connector, embedder, lock_provider=lock)

        assert result == SyncResult(snapshot_id=None, status="failed", diffs_created=0)
        assert session.scalars(select(Snapshot)).all() == []
        assert session.scalars(select(Section)).all() == []
        runs = session.scalars(select(SyncRun)).all()
        assert len(runs) == 1
        assert runs[0].status == "failed"
        assert runs[0].snapshot_id is None
        assert runs[0].error_message is not None
        assert "upstream 503" in runs[0].error_message

        # Lock was released in finally.
        assert lock.try_acquire(source.external_key) is True
        lock.release(source.external_key)


def test_mid_transaction_failure_rolls_back_snapshot_and_preserves_current():
    engine = _make_sqlite_engine()
    t0 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    t1 = datetime(2026, 2, 10, 12, 0, tzinfo=UTC)
    p1 = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.10.0",
        published_at=t0,
        sections=[_make_section("docs/a.md#a", "A", "Original content v1.")],
    )
    p2 = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.11.0",
        published_at=t1,
        sections=[_make_section("docs/a.md#a", "A", "Updated content v2.")],
    )
    connector = StubConnector({"v2.10.0": p1, "v2.11.0": p2})

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()

        r1 = sync_source(
            session, source, connector, HashFakeEmbeddingProvider(), "v2.10.0", lock_provider=lock
        )
        assert r1.status == "synced"
        original_synced_at = session.get(Source, source.id).last_synced_at

        with patch(
            "truthgraph.ingestion.service.compute_section_diffs",
            side_effect=RuntimeError("diff boom"),
        ):
            r2 = sync_source(
                session,
                source,
                connector,
                HashFakeEmbeddingProvider(),
                "v2.11.0",
                lock_provider=lock,
            )

        assert r2 == SyncResult(snapshot_id=None, status="failed", diffs_created=0)
        snapshots = session.scalars(select(Snapshot)).all()
        assert len(snapshots) == 1
        assert snapshots[0].id == r1.snapshot_id

        sections = session.scalars(select(Section)).all()
        assert len(sections) == 1
        assert sections[0].is_current is True
        assert sections[0].valid_until is None
        assert session.get(Source, source.id).last_synced_at == original_synced_at

        failed_runs = session.scalars(select(SyncRun).where(SyncRun.status == "failed")).all()
        assert len(failed_runs) == 1
        assert "diff boom" in (failed_runs[0].error_message or "")

        # Wrong embedding count also fails cleanly and rolls back.
        r3 = sync_source(
            session, source, connector, WrongCountEmbedder(), "v2.11.0", lock_provider=lock
        )
        assert r3 == SyncResult(snapshot_id=None, status="failed", diffs_created=0)
        assert len(session.scalars(select(Snapshot)).all()) == 1
        assert lock.try_acquire(source.external_key) is True
        lock.release(source.external_key)


def test_mid_transaction_db_failure_rolls_back_swapped_sections():
    engine = _make_sqlite_engine()
    t0 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    t1 = datetime(2026, 2, 10, 12, 0, tzinfo=UTC)
    p1 = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.10.0",
        published_at=t0,
        sections=[_make_section("docs/a.md#a", "A", "Original content v1.")],
    )
    p2 = SnapshotPayload(
        external_key="pydantic/pydantic",
        version_id="v2.11.0",
        published_at=t1,
        sections=[_make_section("docs/a.md#a", "A", "Updated content v2.")],
    )
    connector = StubConnector({"v2.10.0": p1, "v2.11.0": p2})

    with Session(engine) as session:
        source = _make_source(session)
        lock = InProcessLockProvider()

        r1 = sync_source(
            session, source, connector, HashFakeEmbeddingProvider(), "v2.10.0", lock_provider=lock
        )
        assert r1.status == "synced"
        original_synced_at = session.get(Source, source.id).last_synced_at
        observed_in_tx: dict[str, Any] = {}

        def _fail_on_section_diff_flush(
            sess: Session, _flush_context: Any, _instances: Any
        ) -> None:
            if any(isinstance(obj, SectionDiff) for obj in sess.new):
                # Prove DB writes already occurred inside the open transaction before failing.
                with sess.no_autoflush:
                    observed_in_tx["snapshot_count"] = len(sess.scalars(select(Snapshot)).all())
                    observed_in_tx["old_current"] = sess.scalars(
                        select(Section.is_current).where(Section.snapshot_id == r1.snapshot_id)
                    ).one()
                    observed_in_tx["new_section_count"] = len(
                        sess.scalars(
                            select(Section).where(Section.snapshot_id != r1.snapshot_id)
                        ).all()
                    )
                raise RuntimeError("diff flush boom")

        event.listen(session, "before_flush", _fail_on_section_diff_flush)
        try:
            r2 = sync_source(
                session,
                source,
                connector,
                HashFakeEmbeddingProvider(),
                "v2.11.0",
                lock_provider=lock,
            )
        finally:
            event.remove(session, "before_flush", _fail_on_section_diff_flush)

        assert r2 == SyncResult(snapshot_id=None, status="failed", diffs_created=0)
        assert observed_in_tx == {
            "snapshot_count": 2,
            "old_current": False,
            "new_section_count": 1,
        }
        assert lock.try_acquire(source.external_key) is True
        lock.release(source.external_key)

    # Verify committed state from a fresh session: zero partial v2 rows, v1 remains current.
    with Session(engine) as verify_session:
        snapshots = verify_session.scalars(select(Snapshot)).all()
        assert len(snapshots) == 1
        assert snapshots[0].id == r1.snapshot_id

        sections = verify_session.scalars(select(Section)).all()
        assert len(sections) == 1
        assert sections[0].snapshot_id == r1.snapshot_id
        assert sections[0].is_current is True
        assert sections[0].valid_until is None
        assert verify_session.scalars(select(SectionDiff)).all() == []
        assert verify_session.get(Source, source.id).last_synced_at == original_synced_at

        failed_runs = verify_session.scalars(
            select(SyncRun).where(SyncRun.status == "failed")
        ).all()
        assert len(failed_runs) == 1
        assert "diff flush boom" in (failed_runs[0].error_message or "")


def test_postgres_dialect_advisory_lock_and_tsv_compilation(caplog):
    class FakeResult:
        def __init__(self, value: Any) -> None:
            self._value = value

        def scalar(self) -> Any:
            return self._value

    class FakeScalarResult:
        def __init__(self, values: list[Any]) -> None:
            self._values = values

        def first(self) -> Any:
            return self._values[0] if self._values else None

        def all(self) -> list[Any]:
            return list(self._values)

    class FakeDialect:
        name = "postgresql"

    class FakePgConnection:
        def __init__(
            self,
            *,
            lock_acquired: bool,
            unlock_result: bool = True,
            unlock_error: Exception | None = None,
        ) -> None:
            self.dialect = FakeDialect()
            self.lock_acquired = lock_acquired
            self.unlock_result = unlock_result
            self.unlock_error = unlock_error
            self.execution_opts: list[dict[str, Any]] = []
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.closed = False

        def execution_options(self, **kwargs: Any) -> FakePgConnection:
            self.execution_opts.append(kwargs)
            return self

        def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> FakeResult:
            assert not self.closed
            sql = str(stmt)
            self.calls.append((sql, dict(params or {})))
            if "pg_try_advisory_lock" in sql:
                return FakeResult(self.lock_acquired)
            if "pg_advisory_unlock" in sql:
                if self.unlock_error is not None:
                    raise self.unlock_error
                return FakeResult(self.unlock_result)
            raise AssertionError(f"Unexpected SQL on lock connection: {sql}")

        def close(self) -> None:
            self.closed = True

    class FakePgEngine:
        def __init__(
            self,
            *,
            lock_acquired: bool,
            unlock_result: bool = True,
            unlock_error: Exception | None = None,
        ) -> None:
            self.dialect = FakeDialect()
            self._lock_acquired = lock_acquired
            self._unlock_result = unlock_result
            self._unlock_error = unlock_error
            self.checked_out: list[FakePgConnection] = []

        def connect(self) -> FakePgConnection:
            conn = FakePgConnection(
                lock_acquired=self._lock_acquired,
                unlock_result=self._unlock_result,
                unlock_error=self._unlock_error,
            )
            self.checked_out.append(conn)
            return conn

    class FakePgSession:
        def __init__(
            self,
            bind: FakePgEngine | FakePgConnection,
            *,
            existing_snapshot_id: uuid.UUID | None = None,
        ) -> None:
            self._bind = bind
            self._existing_snapshot_id = existing_snapshot_id
            self._pending: list[Any] = []
            self.pool_generation = 0
            self.commits = 0
            self.rollbacks = 0
            self.writes: list[Any] = []

        def get_bind(self) -> FakePgEngine | FakePgConnection:
            return self._bind

        def scalars(self, stmt: Any) -> FakeScalarResult:
            sql = str(stmt)
            if "FROM snapshots" in sql:
                if self._existing_snapshot_id is not None:
                    return FakeScalarResult([self._existing_snapshot_id])
                return FakeScalarResult([])
            if "FROM sections" in sql:
                return FakeScalarResult([])
            raise AssertionError(f"Unexpected scalars SQL: {sql}")

        def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> FakeResult:
            sql = str(stmt)
            # Lock SQL must never run on the session connection (pooling leak bug).
            assert "pg_try_advisory_lock" not in sql
            assert "pg_advisory_unlock" not in sql
            self.writes.append((self.pool_generation, sql, dict(params or {})))
            return FakeResult(None)

        def add(self, obj: Any) -> None:
            self._pending.append(obj)
            self.writes.append((self.pool_generation, type(obj).__name__, obj))

        def add_all(self, objs: list[Any]) -> None:
            for obj in objs:
                self.add(obj)

        def flush(self) -> None:
            for obj in self._pending:
                if hasattr(obj, "id") and getattr(obj, "id", None) is None:
                    obj.id = uuid.uuid4()
            self._pending.clear()

        def get(self, _model: Any, _pk: Any) -> None:
            return None

        def commit(self) -> None:
            self.flush()
            self.commits += 1
            self.pool_generation += 1

        def rollback(self) -> None:
            self._pending.clear()
            self.rollbacks += 1
            self.pool_generation += 1

    source = Source(
        id=uuid.uuid4(),
        connector_type="github_docs",
        external_key="fastapi/fastapi",
        display_name="FastAPI",
    )
    payload = SnapshotPayload(
        external_key="fastapi/fastapi",
        version_id="0.115.0",
        published_at=datetime(2026, 2, 1, 12, 0, tzinfo=UTC),
        sections=[_make_section("docs/a.md#a", "A", "FastAPI docs.")],
    )
    ok_connector = StubConnector({None: payload, "0.115.0": payload})
    fail_connector = StubConnector(RuntimeError("should not run"))

    # 1. Contended Postgres advisory lock -> locked_skipped, no unlock, conn closed.
    locked_engine = FakePgEngine(lock_acquired=False)
    locked_session = FakePgSession(locked_engine)
    res_locked = sync_source(
        locked_session,  # type: ignore[arg-type]
        source,
        fail_connector,
        HashFakeEmbeddingProvider(),
    )
    assert res_locked == SyncResult(snapshot_id=None, status="locked_skipped", diffs_created=0)
    assert len(locked_engine.checked_out) == 1
    locked_conn = locked_engine.checked_out[0]
    assert locked_conn.execution_opts == [{"isolation_level": "AUTOCOMMIT"}]
    assert locked_conn.calls == [
        ("SELECT pg_try_advisory_lock(hashtext(:key))", {"key": "fastapi/fastapi"})
    ]
    assert locked_conn.closed is True
    assert locked_session.writes == []

    # 2. already_exists -> acquire and unlock run on exact same pinned conn and close it.
    existing_id = uuid.uuid4()
    exists_engine = FakePgEngine(lock_acquired=True)
    exists_session = FakePgSession(exists_engine, existing_snapshot_id=existing_id)
    res_exists = sync_source(
        exists_session,  # type: ignore[arg-type]
        source,
        ok_connector,
        HashFakeEmbeddingProvider(),
        "0.115.0",
    )
    assert res_exists == SyncResult(
        snapshot_id=existing_id, status="already_exists", diffs_created=0
    )
    assert len(exists_engine.checked_out) == 1
    exists_conn = exists_engine.checked_out[0]
    assert exists_conn.execution_opts == [{"isolation_level": "AUTOCOMMIT"}]
    assert exists_conn.calls == [
        ("SELECT pg_try_advisory_lock(hashtext(:key))", {"key": "fastapi/fastapi"}),
        ("SELECT pg_advisory_unlock(hashtext(:key))", {"key": "fastapi/fastapi"}),
    ]
    assert exists_conn.closed is True
    assert exists_session.writes == []

    # 3. synced -> commit bumps pool generation, unlock still uses exact same pinned conn.
    synced_engine = FakePgEngine(lock_acquired=True)
    synced_session = FakePgSession(synced_engine)
    res_synced = sync_source(
        synced_session,  # type: ignore[arg-type]
        source,
        ok_connector,
        HashFakeEmbeddingProvider(),
    )
    assert res_synced.status == "synced"
    assert res_synced.snapshot_id is not None
    assert synced_session.commits == 1
    assert synced_session.pool_generation == 1
    assert len(synced_engine.checked_out) == 1
    synced_conn = synced_engine.checked_out[0]
    assert synced_conn.execution_opts == [{"isolation_level": "AUTOCOMMIT"}]
    assert synced_conn.calls == [
        ("SELECT pg_try_advisory_lock(hashtext(:key))", {"key": "fastapi/fastapi"}),
        ("SELECT pg_advisory_unlock(hashtext(:key))", {"key": "fastapi/fastapi"}),
    ]
    assert synced_conn.closed is True

    # 4. failed -> rollback + failed SyncRun commit bump pool generation, same pinned conn unlocks.
    fail_engine = FakePgEngine(lock_acquired=True)
    fail_session = FakePgSession(fail_engine)
    res_fail = sync_source(
        fail_session,  # type: ignore[arg-type]
        source,
        fail_connector,
        HashFakeEmbeddingProvider(),
    )
    assert res_fail == SyncResult(snapshot_id=None, status="failed", diffs_created=0)
    assert fail_session.rollbacks == 1
    assert fail_session.commits == 1
    assert fail_session.pool_generation == 2
    assert len(fail_engine.checked_out) == 1
    fail_conn = fail_engine.checked_out[0]
    assert fail_conn.calls == [
        ("SELECT pg_try_advisory_lock(hashtext(:key))", {"key": "fastapi/fastapi"}),
        ("SELECT pg_advisory_unlock(hashtext(:key))", {"key": "fastapi/fastapi"}),
    ]
    assert fail_conn.closed is True

    # 5. False/raising unlock logs warning/exception, closes conn, preserves SyncResult.
    false_unlock_engine = FakePgEngine(lock_acquired=True, unlock_result=False)
    with caplog.at_level("WARNING", logger="truthgraph.ingestion.service"):
        res_false_unlock = sync_source(
            FakePgSession(false_unlock_engine),  # type: ignore[arg-type]
            source,
            ok_connector,
            HashFakeEmbeddingProvider(),
        )
    assert res_false_unlock.status == "synced"
    assert false_unlock_engine.checked_out[0].closed is True
    assert "pg_advisory_unlock returned false" in caplog.text

    err_unlock_engine = FakePgEngine(lock_acquired=True, unlock_error=RuntimeError("unlock failed"))
    caplog.clear()
    with caplog.at_level("ERROR", logger="truthgraph.ingestion.service"):
        res_err_unlock = sync_source(
            FakePgSession(err_unlock_engine),  # type: ignore[arg-type]
            source,
            ok_connector,
            HashFakeEmbeddingProvider(),
        )
    assert res_err_unlock.status == "synced"
    assert err_unlock_engine.checked_out[0].closed is True
    assert "Failed to release PostgreSQL advisory lock" in caplog.text

    # 6. Pre-bound Connection bind is reused directly and never closed by sync_source.
    direct_conn = FakePgConnection(lock_acquired=True)
    direct_session = FakePgSession(direct_conn)
    res_direct = sync_source(
        direct_session,  # type: ignore[arg-type]
        source,
        ok_connector,
        HashFakeEmbeddingProvider(),
    )
    assert res_direct.status == "synced"
    assert direct_conn.calls == [
        ("SELECT pg_try_advisory_lock(hashtext(:key))", {"key": "fastapi/fastapi"}),
        ("SELECT pg_advisory_unlock(hashtext(:key))", {"key": "fastapi/fastapi"}),
    ]
    assert direct_conn.closed is False

    # PostgreSQL TSV builder compiles to to_tsvector('english', ...).
    tsv_expr = _build_tsv_value("postgresql", "Intro", "FastAPI uses Pydantic.")
    compiled = str(tsv_expr.compile(dialect=postgresql.dialect()))
    assert "to_tsvector(" in compiled


def test_prune_unreferenced_embeddings_preserves_recent_and_referenced_sections():
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider()
    base_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    payloads: dict[str | None, SnapshotPayload] = {}
    for idx in range(1, 6):
        version = f"v{idx}.0.0"
        # sec_diffed changes only between v1 -> v2; sec_unchanged and sec_cited stay identical.
        diffed_content = "Old threshold is 10." if idx == 1 else "New threshold is 20."
        payloads[version] = SnapshotPayload(
            external_key="pydantic/pydantic",
            version_id=version,
            published_at=base_time + timedelta(days=idx),
            sections=[
                _make_section("docs/unchanged.md#u", "Unchanged", "Stable documentation text."),
                _make_section("docs/diffed.md#d", "Diffed", diffed_content),
                _make_section("docs/cited.md#c", "Cited", "Frequently referenced API contract."),
            ],
        )
    connector = StubConnector(payloads)

    with Session(engine) as session:
        source = _make_source(session)
        other_source = _make_source(session, external_key="other/repo", display_name="Other")
        lock = InProcessLockProvider()

        snap_ids: list[uuid.UUID] = []
        for idx in range(1, 6):
            res = sync_source(
                session, source, connector, embedder, f"v{idx}.0.0", lock_provider=lock
            )
            assert res.status == "synced"
            assert res.snapshot_id is not None
            snap_ids.append(res.snapshot_id)

        # Create an old non-current section on another source to ensure pruning is source-scoped.
        other_snap1 = Snapshot(
            source_id=other_source.id,
            version_id="o1",
            published_at=base_time,
            ingested_at=base_time,
        )
        session.add(other_snap1)
        session.flush()
        other_sec = Section(
            snapshot_id=other_snap1.id,
            source_id=other_source.id,
            section_key="docs/o.md#o",
            title="O",
            content="Other repo old section.",
            content_hash="b" * 64,
            embedding=[0.5] * EMBEDDING_DIM,
            entities=[],
            valid_from=base_time,
            valid_until=base_time + timedelta(days=1),
            is_current=False,
        )
        session.add(other_sec)

        # Cite v1's docs/cited.md#c in claim_evidence.
        v1_cited = session.scalars(
            select(Section).where(
                Section.snapshot_id == snap_ids[0], Section.section_key == "docs/cited.md#c"
            )
        ).one()
        answer = Answer(
            artifact_type="qa",
            question="What is the API contract?",
            temporal_intent="current_state",
            answer_text="The API contract is stable.",
            status=AnswerStatus.VERIFIED.value,
        )
        session.add(answer)
        session.flush()
        claim = Claim(
            answer_id=answer.id,
            claim_index=0,
            claim_type="verifiable_fact",
            claim_text="The API contract is stable.",
            verification_status="supported",
            verifier_model="mock-nli",
            thresholds_version="v1",
        )
        session.add(claim)
        session.flush()
        session.add(
            ClaimEvidence(
                claim_id=claim.id,
                section_id=v1_cited.id,
                section_key=v1_cited.section_key,
                source_id=source.id,
                relation="verified_support",
                nli_label="entailment",
                nli_score=0.95,
                verifier_model="mock-nli",
            )
        )
        session.commit()

        with pytest.raises(ValueError, match="keep_last_n"):
            prune_unreferenced_embeddings(session, source.id, keep_last_n=-1)

        pruned = prune_unreferenced_embeddings(session, source.id, keep_last_n=3)
        # Only v1 and v2 docs/unchanged.md#u should be pruned:
        # - v1/v2 docs/diffed.md#d are referenced by the v1->v2 SectionDiff
        # - v1 docs/cited.md#c is referenced by ClaimEvidence
        # - v2 docs/cited.md#c IS unreferenced! -> total 3 pruned (v1 u, v2 u, v2 c)
        assert pruned == 3

        session.expire_all()
        by_snap_key = {
            (sec.snapshot_id, sec.section_key): sec
            for sec in session.scalars(select(Section).where(Section.source_id == source.id)).all()
        }

        assert by_snap_key[(snap_ids[0], "docs/unchanged.md#u")].embedding is None
        assert by_snap_key[(snap_ids[1], "docs/unchanged.md#u")].embedding is None
        assert by_snap_key[(snap_ids[1], "docs/cited.md#c")].embedding is None

        # Referenced sections never pruned.
        assert by_snap_key[(snap_ids[0], "docs/diffed.md#d")].embedding is not None
        assert by_snap_key[(snap_ids[1], "docs/diffed.md#d")].embedding is not None
        assert by_snap_key[(snap_ids[0], "docs/cited.md#c")].embedding is not None

        # Newest 3 snapshots (v3, v4, v5) never pruned.
        for snap_id in snap_ids[2:]:
            for key in ("docs/unchanged.md#u", "docs/diffed.md#d", "docs/cited.md#c"):
                assert by_snap_key[(snap_id, key)].embedding is not None

        # Other source untouched.
        reloaded_other = session.get(Section, other_sec.id)
        assert reloaded_other is not None
        assert reloaded_other.embedding is not None

        # Re-running is idempotent (0 more pruned).
        assert prune_unreferenced_embeddings(session, source.id, keep_last_n=3) == 0

        # keep_last_n=0 never touches is_current=True sections.
        prune_unreferenced_embeddings(session, source.id, keep_last_n=0)
        session.expire_all()
        for key in ("docs/unchanged.md#u", "docs/diffed.md#d", "docs/cited.md#c"):
            assert session.scalars(
                select(Section).where(
                    Section.snapshot_id == snap_ids[4], Section.section_key == key
                )
            ).one().embedding is not None
