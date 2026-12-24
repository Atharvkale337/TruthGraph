from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from sqlalchemy import func, select, text, update
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session

from truthgraph.connectors.base import NormalizedSection, SourceConnector
from truthgraph.db.models import ClaimEvidence, Section, SectionDiff, Snapshot, Source, SyncRun
from truthgraph.ingestion.diff_engine import (
    compute_content_hash,
    compute_section_diffs,
    normalize_text,
)
from truthgraph.ingestion.entities import extract_entities
from truthgraph.ml.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)

SyncStatus = Literal["synced", "already_exists", "locked_skipped", "failed"]


@dataclass(slots=True)
class SyncResult:
    """Outcome summary returned by sync_source."""

    snapshot_id: uuid.UUID | None
    status: SyncStatus
    diffs_created: int


class LockProvider(Protocol):
    """Non-blocking per-source lock contract guarding concurrent syncs."""

    def try_acquire(self, key: str) -> bool:
        """Attempt to acquire the lock for key without blocking."""
        ...

    def release(self, key: str) -> None:
        """Release a previously acquired lock for key."""
        ...


class InProcessLockProvider:
    """Thread-safe non-blocking lock registry used on SQLite and local tests."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._held: set[str] = set()

    def try_acquire(self, key: str) -> bool:
        with self._guard:
            if key in self._held:
                return False
            self._held.add(key)
            return True

    def release(self, key: str) -> None:
        with self._guard:
            self._held.discard(key)


DEFAULT_LOCK_PROVIDER = InProcessLockProvider()


class _PostgresAdvisoryLock:
    """Session-level PostgreSQL advisory lock pinned to one backend connection."""

    def __init__(self, bind: Engine | Connection) -> None:
        self._bind = bind
        self._conn: Connection | None = None
        self._owns_conn = False

    def try_acquire(self, key: str) -> bool:
        connect = getattr(self._bind, "connect", None)
        if callable(connect):
            raw_conn = connect()
            owns_conn = True
            try:
                conn = raw_conn.execution_options(isolation_level="AUTOCOMMIT")
            except Exception:
                raw_conn.close()
                raise
        else:
            conn = self._bind
            owns_conn = False

        try:
            acquired = bool(
                conn.execute(
                    text("SELECT pg_try_advisory_lock(hashtext(:key))"),
                    {"key": key},
                ).scalar()
            )
        except Exception:
            if owns_conn:
                conn.close()
            raise

        if not acquired:
            if owns_conn:
                conn.close()
            return False

        self._conn = conn
        self._owns_conn = owns_conn
        return True

    def release(self, key: str) -> None:
        conn = self._conn
        owns_conn = self._owns_conn
        self._conn = None
        self._owns_conn = False
        if conn is None:
            return
        try:
            unlocked = bool(
                conn.execute(
                    text("SELECT pg_advisory_unlock(hashtext(:key))"),
                    {"key": key},
                ).scalar()
            )
            if not unlocked:
                logger.warning("pg_advisory_unlock returned false for key=%s", key)
        except Exception:
            logger.exception("Failed to release PostgreSQL advisory lock for key=%s", key)
        finally:
            if owns_conn:
                try:
                    conn.close()
                except Exception:
                    logger.exception(
                        "Failed to close PostgreSQL advisory lock connection for key=%s", key
                    )


def _resolve_lock_provider(
    bind: Engine | Connection,
    lock_provider: LockProvider | None,
) -> LockProvider:
    if lock_provider is not None:
        return lock_provider
    if bind.dialect.name == "postgresql":
        return _PostgresAdvisoryLock(bind)
    return DEFAULT_LOCK_PROVIDER


def _build_tsv_value(dialect_name: str, title: str, content: str) -> Any:
    combined = f"{title} {content}"
    if dialect_name == "postgresql":
        return func.to_tsvector("english", combined)
    return normalize_text(combined).lower()


def _find_existing_snapshot_id(
    session: Session, source_id: uuid.UUID, version_id: str
) -> uuid.UUID | None:
    return session.scalars(
        select(Snapshot.id).where(
            Snapshot.source_id == source_id,
            Snapshot.version_id == version_id,
        )
    ).first()


def _record_failed_sync_run(
    session: Session,
    *,
    source_id: uuid.UUID,
    started_at: datetime,
    start_mono: float,
    error_message: str,
) -> None:
    finished_at = datetime.now(UTC)
    duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
    session.add(
        SyncRun(
            source_id=source_id,
            snapshot_id=None,
            stage="ingest",
            status="failed",
            sections_diffed=0,
            candidates_found=0,
            nli_calls=0,
            llm_calls=0,
            duration_ms=duration_ms,
            error_message=error_message,
            started_at=started_at,
            finished_at=finished_at,
        )
    )
    session.commit()


def sync_source(
    session: Session,
    source: Source,
    connector: SourceConnector,
    embedder: EmbeddingProvider,
    version_id: str | None = None,
    *,
    lock_provider: LockProvider | None = None,
) -> SyncResult:
    """Ingest a source snapshot atomically under a per-source advisory lock.

    Zero LLM API calls are made during ingestion; embeddings are produced locally
    by `embedder` and entities are extracted deterministically.
    """
    started_at = datetime.now(UTC)
    start_mono = time.monotonic()
    # Capture scalar identifiers before any rollback can expire ORM attributes.
    source_id = source.id
    external_key = source.external_key
    bind = session.get_bind()
    dialect_name = bind.dialect.name
    lock = _resolve_lock_provider(bind, lock_provider)

    if not lock.try_acquire(external_key):
        return SyncResult(snapshot_id=None, status="locked_skipped", diffs_created=0)

    try:
        if version_id is not None:
            existing_id = _find_existing_snapshot_id(session, source_id, version_id)
            if existing_id is not None:
                return SyncResult(
                    snapshot_id=existing_id,
                    status="already_exists",
                    diffs_created=0,
                )

        payload = connector.fetch_snapshot(version_id)

        existing_id = _find_existing_snapshot_id(session, source_id, payload.version_id)
        if existing_id is not None:
            return SyncResult(
                snapshot_id=existing_id,
                status="already_exists",
                diffs_created=0,
            )

        texts_to_embed = [
            f"{sec.title}\n\n{sec.content}".strip() if sec.title else sec.content
            for sec in payload.sections
        ]
        embeddings = embedder.embed_texts(texts_to_embed)
        if len(embeddings) != len(payload.sections):
            raise ValueError(
                f"Embedder returned {len(embeddings)} vectors for {len(payload.sections)} sections"
            )

        entities_by_idx = [
            extract_entities(f"{sec.title}\n{sec.content}" if sec.title else sec.content)
            for sec in payload.sections
        ]
        hashes_by_idx = [compute_content_hash(sec.content) for sec in payload.sections]

        current_sections = session.scalars(
            select(Section).where(
                Section.source_id == source_id,
                Section.is_current.is_(True),
            )
        ).all()

        if current_sections:
            parent_snapshot_id: uuid.UUID | None = current_sections[0].snapshot_id
        else:
            parent_snapshot_id = session.scalars(
                select(Snapshot.id)
                .where(Snapshot.source_id == source_id)
                .order_by(
                    Snapshot.published_at.desc(),
                    Snapshot.ingested_at.desc(),
                    Snapshot.id.desc(),
                )
                .limit(1)
            ).first()

        old_section_id_by_key: dict[str, uuid.UUID] = {}
        diff_records = []
        if parent_snapshot_id is not None:
            old_normalized: list[NormalizedSection] = []
            embeddings_by_key: dict[str, list[float]] = {}
            for old_sec in current_sections:
                old_section_id_by_key[old_sec.section_key] = old_sec.id
                old_normalized.append(
                    NormalizedSection(
                        section_key=old_sec.section_key,
                        title=old_sec.title,
                        content=old_sec.content,
                        url="",
                    )
                )
                if old_sec.embedding is not None:
                    embeddings_by_key[old_sec.section_key] = old_sec.embedding

            for new_sec, vec in zip(payload.sections, embeddings, strict=True):
                embeddings_by_key[new_sec.section_key] = vec

            diff_records = compute_section_diffs(
                old_normalized,
                payload.sections,
                embeddings_by_key,
            )

        now = datetime.now(UTC)
        new_snapshot = Snapshot(
            source_id=source_id,
            version_id=payload.version_id,
            parent_snapshot_id=parent_snapshot_id,
            published_at=payload.published_at,
            ingested_at=now,
            impact_status="pending",
            metadata_json=dict(payload.metadata),
        )
        session.add(new_snapshot)
        session.flush()

        # Atomic single-transaction swap: retire previous current rows before inserting new ones.
        session.execute(
            update(Section)
            .where(Section.source_id == source_id, Section.is_current.is_(True))
            .values(is_current=False, valid_until=payload.published_at)
        )

        new_sections: list[Section] = []
        for idx, new_sec in enumerate(payload.sections):
            section_row = Section(
                snapshot_id=new_snapshot.id,
                source_id=source_id,
                section_key=new_sec.section_key,
                title=new_sec.title,
                content=new_sec.content,
                content_hash=hashes_by_idx[idx],
                tsv=_build_tsv_value(dialect_name, new_sec.title, new_sec.content),
                embedding=embeddings[idx],
                entities=entities_by_idx[idx],
                valid_from=payload.published_at,
                valid_until=None,
                is_current=True,
            )
            new_sections.append(section_row)
        session.add_all(new_sections)
        session.flush()

        new_section_id_by_key = {row.section_key: row.id for row in new_sections}
        diff_rows = [
            SectionDiff(
                source_id=source_id,
                from_snapshot_id=parent_snapshot_id,
                to_snapshot_id=new_snapshot.id,
                diff_type=record.diff_type,
                old_section_ids=[old_section_id_by_key[key] for key in record.old_keys],
                new_section_ids=[new_section_id_by_key[key] for key in record.new_keys],
                similarity_score=record.similarity_score,
            )
            for record in diff_records
        ]
        if diff_rows:
            session.add_all(diff_rows)

        attached_source = session.get(Source, source_id)
        if attached_source is not None:
            attached_source.last_synced_at = now

        duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
        session.add(
            SyncRun(
                source_id=source_id,
                snapshot_id=new_snapshot.id,
                stage="ingest",
                status="completed",
                sections_diffed=len(diff_rows),
                candidates_found=0,
                nli_calls=0,
                llm_calls=0,
                duration_ms=duration_ms,
                error_message=None,
                started_at=started_at,
                finished_at=now,
            )
        )
        session.commit()
        return SyncResult(
            snapshot_id=new_snapshot.id,
            status="synced",
            diffs_created=len(diff_rows),
        )
    except Exception as exc:
        session.rollback()
        _record_failed_sync_run(
            session,
            source_id=source_id,
            started_at=started_at,
            start_mono=start_mono,
            error_message=str(exc),
        )
        return SyncResult(snapshot_id=None, status="failed", diffs_created=0)
    finally:
        lock.release(external_key)


def prune_unreferenced_embeddings(
    session: Session,
    source_id: uuid.UUID,
    keep_last_n: int = 3,
) -> int:
    """Clear embeddings on old non-current sections not referenced by evidence or diffs."""
    if keep_last_n < 0:
        raise ValueError("keep_last_n must be >= 0")

    keep_snapshot_ids: list[uuid.UUID] = []
    if keep_last_n > 0:
        keep_snapshot_ids = list(
            session.scalars(
                select(Snapshot.id)
                .where(Snapshot.source_id == source_id)
                .order_by(
                    Snapshot.published_at.desc(),
                    Snapshot.ingested_at.desc(),
                    Snapshot.id.desc(),
                )
                .limit(keep_last_n)
            ).all()
        )

    protected_ids: set[uuid.UUID] = set(
        session.scalars(
            select(ClaimEvidence.section_id)
            .join(Section, Section.id == ClaimEvidence.section_id)
            .where(Section.source_id == source_id)
        ).all()
    )
    diff_id_rows = session.execute(
        select(SectionDiff.old_section_ids, SectionDiff.new_section_ids).where(
            SectionDiff.source_id == source_id
        )
    ).all()
    for old_ids, new_ids in diff_id_rows:
        protected_ids.update(old_ids or ())
        protected_ids.update(new_ids or ())

    stmt = (
        update(Section)
        .where(
            Section.source_id == source_id,
            Section.is_current.is_(False),
            Section.embedding.is_not(None),
        )
        .values(embedding=None)
    )
    if keep_snapshot_ids:
        stmt = stmt.where(Section.snapshot_id.not_in(keep_snapshot_ids))
    if protected_ids:
        stmt = stmt.where(Section.id.not_in(protected_ids))

    result = session.execute(stmt)
    session.commit()
    return int(result.rowcount or 0)
