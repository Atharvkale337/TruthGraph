from __future__ import annotations

import json
import logging
import re
import uuid
from collections import defaultdict
from collections.abc import Generator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from truthgraph.api.app import AppDependencies
from truthgraph.api.schemas import (
    AnswerResponse,
    AskRequest,
    ClaimResponse,
    ConflictingSectionResponse,
    DriftInboxItem,
    DriftInboxResponse,
    EvidenceResponse,
    ImpactSummaryResponse,
    SourceCreateRequest,
    SourceResponse,
    SyncHealthResponse,
    SyncRunResponse,
    SyncSourceRequest,
    SyncSourceResponse,
    VerifyClaimsRequest,
    VerifyClaimsResponse,
)
from truthgraph.db.models import (
    Answer,
    CandidateRepair,
    Claim,
    ClaimEvidence,
    InvalidationEvent,
    Section,
    Snapshot,
    Source,
    SyncRun,
)
from truthgraph.domain.state_machine import AnswerStatus, InvalidStateTransitionError
from truthgraph.impact.engine import run_impact_for_snapshot
from truthgraph.impact.review import approve_candidate, archive_answer, keep_original
from truthgraph.ingestion.service import sync_source
from truthgraph.verification.qa_service import (
    DraftVerificationResult,
    _get_verifier_model,
    ask_verified,
    verify_draft_claims,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

DRIFT_STATUS_KEYS: tuple[str, ...] = (
    AnswerStatus.NEEDS_REVIEW.value,
    AnswerStatus.STALE.value,
    AnswerStatus.SUPERSEDED.value,
    AnswerStatus.VERIFIED_OVERRIDE.value,
    AnswerStatus.ARCHIVED.value,
)
_CORE_DRIFT_STATUSES: tuple[str, ...] = (
    AnswerStatus.NEEDS_REVIEW.value,
    AnswerStatus.STALE.value,
    AnswerStatus.SUPERSEDED.value,
)
_VALID_ANSWER_STATUSES: frozenset[str] = frozenset(s.value for s in AnswerStatus)

_REDACTED_SYNC_ERROR = "Pipeline run failed; details redacted from API response"
_RAW_EXCEPTION_REASON_RE = re.compile(
    r"^(Supersession check failed|Repair retrieval failed|Repair LLM generation failed|"
    r"Repair verification failed|Repair embedding failed)\s*\(([^)]+)\):.*$",
    re.DOTALL,
)
_URL_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@")
_AUTH_SCHEME_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|AIza[0-9A-Za-z_-]+|sk-[A-Za-z0-9_-]+)\b"
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|x-goog-api-key|"
    r"token|secret|password|key)(\s*[=:]\s*)['\"]?[^\s&'\",;]+"
)


def _sanitize_sync_error(error_message: str | None) -> str | None:
    if not error_message:
        return None
    return _REDACTED_SYNC_ERROR


def _sanitize_reason(value: str | None) -> str | None:
    if value is None:
        return None
    exc_match = _RAW_EXCEPTION_REASON_RE.match(value)
    if exc_match is not None:
        return f"{exc_match.group(1)} ({exc_match.group(2)})"
    redacted = _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]@", value)
    redacted = _AUTH_SCHEME_RE.sub(r"\1 [REDACTED]", redacted)
    redacted = _TOKEN_PREFIX_RE.sub("[REDACTED]", redacted)
    return _SECRET_KV_RE.sub(r"\1\2[REDACTED]", redacted)


def get_deps(request: Request) -> AppDependencies:
    return request.app.state.deps


def get_request_session(
    deps: AppDependencies = Depends(get_deps),  # noqa: B008
) -> Generator[Session, None, None]:
    session = deps.resolve_session_factory()()
    try:
        yield session
    finally:
        session.close()


def _dedupe_uuids(items: list[uuid.UUID]) -> list[uuid.UUID]:
    return list(dict.fromkeys(items))


def _load_section_metadata(
    session: Session, section_ids: set[uuid.UUID]
) -> dict[uuid.UUID, tuple[Section, str, str]]:
    if not section_ids:
        return {}
    rows = session.execute(
        select(Section, Snapshot.version_id, Source.external_key)
        .join(Snapshot, Section.snapshot_id == Snapshot.id)
        .join(Source, Section.source_id == Source.id)
        .where(Section.id.in_(section_ids))
    ).all()
    return {sec.id: (sec, ver_id, ext_key) for sec, ver_id, ext_key in rows}


def serialize_answer(session: Session, answer: Answer) -> AnswerResponse:
    """Serialize a persisted Answer along with ordered claims and evidence provenance."""
    claim_rows = list(
        session.scalars(
            select(Claim)
            .where(Claim.answer_id == answer.id)
            .order_by(Claim.claim_index.asc(), Claim.id.asc())
        ).all()
    )
    claim_ids = [claim.id for claim in claim_rows]
    evidence_by_claim: dict[uuid.UUID, list[ClaimEvidence]] = defaultdict(list)
    section_ids: set[uuid.UUID] = set()
    if claim_ids:
        ev_rows = list(
            session.scalars(
                select(ClaimEvidence)
                .where(ClaimEvidence.claim_id.in_(claim_ids))
                .order_by(ClaimEvidence.checked_at.asc(), ClaimEvidence.id.asc())
            ).all()
        )
        for ev in ev_rows:
            evidence_by_claim[ev.claim_id].append(ev)
            section_ids.add(ev.section_id)

    sec_meta = _load_section_metadata(session, section_ids)
    versions: set[str] = set()
    claims: list[ClaimResponse] = []
    for claim in claim_rows:
        ev_responses: list[EvidenceResponse] = []
        for ev in evidence_by_claim.get(claim.id, ()):
            meta = sec_meta.get(ev.section_id)
            sec_title = meta[0].title if meta is not None else None
            ver_id = meta[1] if meta is not None else None
            ext_key = meta[2] if meta is not None else None
            if ver_id is not None:
                versions.add(ver_id)
            ev_responses.append(
                EvidenceResponse(
                    section_id=ev.section_id,
                    section_key=ev.section_key,
                    section_title=sec_title,
                    source_id=ev.source_id,
                    source_external_key=ext_key,
                    source_version=ver_id,
                    relation=ev.relation,
                    nli_label=ev.nli_label,
                    nli_score=ev.nli_score,
                    verifier_model=ev.verifier_model,
                )
            )
        claims.append(
            ClaimResponse(
                claim_index=claim.claim_index,
                claim_text=claim.claim_text,
                claim_type=claim.claim_type,
                entities=list(claim.entities),
                verification_status=claim.verification_status,
                nli_score=claim.nli_score,
                evidence=ev_responses,
            )
        )

    return AnswerResponse(
        id=answer.id,
        artifact_type=answer.artifact_type,
        question=answer.question,
        temporal_intent=answer.temporal_intent,
        as_of_version_id=answer.as_of_version_id,
        answer_text=answer.answer_text,
        status=answer.status,
        is_auto_repaired=answer.is_auto_repaired,
        parent_answer_id=answer.parent_answer_id,
        suppressed_snapshot_id=answer.suppressed_snapshot_id,
        source_versions=sorted(versions),
        claims=claims,
        created_at=answer.created_at,
        updated_at=answer.updated_at,
    )


def serialize_draft_result(
    session: Session,
    result: DraftVerificationResult,
    *,
    verifier_model: str,
) -> VerifyClaimsResponse:
    """Serialize a DraftVerificationResult enriched with source metadata."""
    section_ids: set[uuid.UUID] = {
        match.section_id for claim in result.claims for match in claim.evidence_matches
    }
    sec_meta = _load_section_metadata(session, section_ids)
    versions: set[str] = set()
    claims: list[ClaimResponse] = []
    for claim in result.claims:
        ev_responses: list[EvidenceResponse] = []
        for match in claim.evidence_matches:
            meta = sec_meta.get(match.section_id)
            sec_title = meta[0].title if meta is not None else None
            ver_id = meta[1] if meta is not None else match.version_id
            ext_key = meta[2] if meta is not None else None
            if ver_id is not None:
                versions.add(ver_id)
            ev_responses.append(
                EvidenceResponse(
                    section_id=match.section_id,
                    section_key=match.section_key,
                    section_title=sec_title,
                    source_id=match.source_id,
                    source_external_key=ext_key,
                    source_version=ver_id,
                    relation=(
                        "verified_support"
                        if match.nli_label == "entailment"
                        else f"check_{match.nli_label}"
                    ),
                    nli_label=match.nli_label,
                    nli_score=match.score,
                    verifier_model=verifier_model,
                )
            )
        claims.append(
            ClaimResponse(
                claim_index=claim.claim_index,
                claim_text=claim.claim_text,
                claim_type=claim.claim_type,
                entities=list(claim.entities),
                verification_status=claim.verification_status,
                nli_score=claim.nli_score,
                evidence=ev_responses,
                conflicting_section_ids=list(claim.conflicting_section_ids),
            )
        )

    return VerifyClaimsResponse(
        status=result.status.value,
        answer_text=result.answer_text,
        temporal_intent=result.temporal_intent,
        as_of_version_id=result.as_of_version_id,
        is_auto_repaired=result.is_auto_repaired,
        answer_id=result.answer_id,
        error_message=_sanitize_reason(result.error_message),
        source_versions=sorted(versions),
        claims=claims,
    )


def _latest_snapshots_by_source(session: Session) -> dict[uuid.UUID, Snapshot]:
    ranked = (
        select(
            Snapshot.id.label("snap_id"),
            func.row_number()
            .over(
                partition_by=Snapshot.source_id,
                order_by=(
                    Snapshot.published_at.desc(),
                    Snapshot.ingested_at.desc(),
                    Snapshot.id.desc(),
                ),
            )
            .label("rn"),
        )
    ).subquery()
    rows = session.scalars(
        select(Snapshot).join(ranked, Snapshot.id == ranked.c.snap_id).where(ranked.c.rn == 1)
    ).all()
    return {snap.source_id: snap for snap in rows}


def _to_source_response(source: Source, latest_snapshot: Snapshot | None) -> SourceResponse:
    return SourceResponse(
        id=source.id,
        connector_type=source.connector_type,
        external_key=source.external_key,
        display_name=source.display_name,
        sync_interval_minutes=source.sync_interval_minutes,
        config_json=dict(source.config_json or {}),
        last_synced_at=source.last_synced_at,
        latest_snapshot_id=latest_snapshot.id if latest_snapshot is not None else None,
        latest_snapshot_version=(
            latest_snapshot.version_id if latest_snapshot is not None else None
        ),
        latest_impact_status=(
            latest_snapshot.impact_status if latest_snapshot is not None else None
        ),
    )


def query_drift_inbox(
    session: Session,
    *,
    source_id: uuid.UUID | None = None,
    status_filter: str | None = None,
) -> DriftInboxResponse:
    """Query drift inbox items with triggering snapshot, diffs, and conflict sections."""
    if status_filter is not None and status_filter not in _VALID_ANSWER_STATUSES:
        raise ValueError(f"Unsupported status filter: {status_filter!r}")

    event_answer_ids = select(InvalidationEvent.answer_id)
    answers = list(
        session.scalars(
            select(Answer).where(
                or_(
                    Answer.status.in_(_CORE_DRIFT_STATUSES),
                    Answer.id.in_(event_answer_ids),
                )
            )
        ).all()
    )
    if not answers:
        return DriftInboxResponse(
            total=0,
            counts_by_status={key: 0 for key in DRIFT_STATUS_KEYS},
            items=[],
        )

    answer_ids = [ans.id for ans in answers]

    latest_event_by_answer: dict[uuid.UUID, InvalidationEvent] = {}
    events = session.scalars(
        select(InvalidationEvent)
        .where(InvalidationEvent.answer_id.in_(answer_ids))
        .order_by(InvalidationEvent.created_at.desc(), InvalidationEvent.id.desc())
    ).all()
    for evt in events:
        latest_event_by_answer.setdefault(evt.answer_id, evt)

    latest_candidate_by_answer: dict[uuid.UUID, CandidateRepair] = {}
    candidates = session.scalars(
        select(CandidateRepair)
        .where(CandidateRepair.answer_id.in_(answer_ids))
        .order_by(CandidateRepair.created_at.desc(), CandidateRepair.id.desc())
    ).all()
    for cand in candidates:
        latest_candidate_by_answer.setdefault(cand.answer_id, cand)

    latest_child_by_parent: dict[uuid.UUID, Answer] = {}
    children = session.scalars(
        select(Answer)
        .where(Answer.parent_answer_id.in_(answer_ids))
        .order_by(Answer.created_at.desc(), Answer.id.desc())
    ).all()
    for child in children:
        if child.parent_answer_id is not None:
            latest_child_by_parent.setdefault(child.parent_answer_id, child)

    snapshot_ids: set[uuid.UUID] = set()
    conflict_section_ids: set[uuid.UUID] = set()
    for evt in latest_event_by_answer.values():
        snapshot_ids.add(evt.snapshot_id)
    for cand in latest_candidate_by_answer.values():
        snapshot_ids.add(cand.snapshot_id)
        conflict_section_ids.update(cand.conflicting_section_ids or ())

    snapshot_meta: dict[uuid.UUID, tuple[Snapshot, str]] = {}
    if snapshot_ids:
        snap_rows = session.execute(
            select(Snapshot, Source.external_key)
            .join(Source, Snapshot.source_id == Source.id)
            .where(Snapshot.id.in_(snapshot_ids))
        ).all()
        for snap, ext_key in snap_rows:
            snapshot_meta[snap.id] = (snap, ext_key)

    conflict_meta = _load_section_metadata(session, conflict_section_ids)

    cited_sources_by_answer: dict[uuid.UUID, set[uuid.UUID]] = defaultdict(set)
    if source_id is not None:
        ev_source_rows = session.execute(
            select(Claim.answer_id, ClaimEvidence.source_id)
            .join(ClaimEvidence, ClaimEvidence.claim_id == Claim.id)
            .where(Claim.answer_id.in_(answer_ids))
        ).all()
        for ans_id, ev_src_id in ev_source_rows:
            cited_sources_by_answer[ans_id].add(ev_src_id)

    scoped_items: list[DriftInboxItem] = []
    for ans in answers:
        evt = latest_event_by_answer.get(ans.id)
        cand = latest_candidate_by_answer.get(ans.id)
        child = latest_child_by_parent.get(ans.id)

        trigger_snapshot_id = (
            evt.snapshot_id if evt is not None else (cand.snapshot_id if cand is not None else None)
        )
        snap_entry = snapshot_meta.get(trigger_snapshot_id) if trigger_snapshot_id else None
        trigger_source_id = snap_entry[0].source_id if snap_entry is not None else None
        trigger_source_key = snap_entry[1] if snap_entry is not None else None
        trigger_version = snap_entry[0].version_id if snap_entry is not None else None

        if source_id is not None:
            matches_trigger = trigger_source_id == source_id
            matches_cited = source_id in cited_sources_by_answer.get(ans.id, ())
            if not (matches_trigger or matches_cited):
                continue

        conflicting_sections: list[ConflictingSectionResponse] = []
        if cand is not None:
            for sec_id in _dedupe_uuids(list(cand.conflicting_section_ids or ())):
                sec_entry = conflict_meta.get(sec_id)
                if sec_entry is None:
                    continue
                sec, ver_id, ext_key = sec_entry
                conflicting_sections.append(
                    ConflictingSectionResponse(
                        section_id=sec.id,
                        section_key=sec.section_key,
                        title=sec.title,
                        content=sec.content,
                        source_id=sec.source_id,
                        source_external_key=ext_key,
                        version_id=ver_id,
                    )
                )

        item_created_at = (
            evt.created_at
            if evt is not None
            else (cand.created_at if cand is not None else ans.updated_at)
        )
        scoped_items.append(
            DriftInboxItem(
                answer_id=ans.id,
                artifact_type=ans.artifact_type,
                question=ans.question,
                status=ans.status,
                temporal_intent=ans.temporal_intent,
                as_of_version_id=ans.as_of_version_id,
                old_answer_text=ans.answer_text,
                repaired_answer_id=child.id if child is not None else None,
                repaired_answer_text=child.answer_text if child is not None else None,
                repaired_answer_status=child.status if child is not None else None,
                is_auto_repaired=child.is_auto_repaired if child is not None else False,
                candidate_text=cand.candidate_text if cand is not None else None,
                candidate_failure_reason=(
                    _sanitize_reason(cand.failure_reason) if cand is not None else None
                ),
                trigger_type=evt.trigger_type if evt is not None else None,
                reason=_sanitize_reason(evt.reason) if evt is not None else None,
                snapshot_id=trigger_snapshot_id,
                snapshot_version=trigger_version,
                source_id=trigger_source_id,
                source_external_key=trigger_source_key,
                conflicting_sections=conflicting_sections,
                created_at=item_created_at,
                updated_at=ans.updated_at,
            )
        )

    counts_by_status: dict[str, int] = {key: 0 for key in DRIFT_STATUS_KEYS}
    for item in scoped_items:
        counts_by_status[item.status] = counts_by_status.get(item.status, 0) + 1

    filtered = (
        [item for item in scoped_items if item.status == status_filter]
        if status_filter is not None
        else scoped_items
    )
    filtered.sort(
        key=lambda item: (item.created_at, item.updated_at, str(item.answer_id)),
        reverse=True,
    )
    return DriftInboxResponse(
        total=len(filtered),
        counts_by_status=counts_by_status,
        items=filtered,
    )


def _handle_review_error(exc: Exception) -> HTTPException:
    if isinstance(exc, InvalidStateTransitionError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, ValueError):
        message = str(exc)
        if message.startswith("Answer not found"):
            return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=message)
        if "empty candidate_text" in message:
            return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=message)
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=message)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Review action failed ({type(exc).__name__})",
    )


@router.post("/sources", response_model=SourceResponse, status_code=status.HTTP_201_CREATED)
def create_source(
    payload: SourceCreateRequest,
    session: Session = Depends(get_request_session),  # noqa: B008
) -> SourceResponse:
    existing = session.scalars(
        select(Source.id).where(Source.external_key == payload.external_key)
    ).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Source with external_key {payload.external_key!r} already exists",
        )

    source = Source(
        connector_type=payload.connector_type,
        external_key=payload.external_key,
        display_name=payload.display_name,
        sync_interval_minutes=payload.sync_interval_minutes,
        config_json=dict(payload.config_json),
    )
    session.add(source)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Source with external_key {payload.external_key!r} already exists",
        ) from None
    session.refresh(source)
    return _to_source_response(source, None)


@router.get("/sources", response_model=list[SourceResponse])
def list_sources(
    session: Session = Depends(get_request_session),  # noqa: B008
) -> list[SourceResponse]:
    sources = list(
        session.scalars(
            select(Source).order_by(Source.display_name.asc(), Source.external_key.asc(), Source.id)
        ).all()
    )
    latest_by_source = _latest_snapshots_by_source(session)
    return [_to_source_response(src, latest_by_source.get(src.id)) for src in sources]


@router.post("/sources/{source_id}/sync", response_model=SyncSourceResponse)
def sync_source_endpoint(
    source_id: uuid.UUID,
    payload: SyncSourceRequest | None = None,
    session: Session = Depends(get_request_session),  # noqa: B008
    deps: AppDependencies = Depends(get_deps),  # noqa: B008
) -> SyncSourceResponse:
    source = session.get(Source, source_id)
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source not found: {source_id}",
        )

    version_id = payload.version_id if payload is not None else None
    connector = deps.resolve_connector(source)
    try:
        embedder = deps.resolve_embedder()
        sync_result = sync_source(session, source, connector, embedder, version_id=version_id)
    finally:
        close_fn = getattr(connector, "close", None)
        if callable(close_fn):
            close_fn()

    impact_summary: ImpactSummaryResponse | None = None
    should_run_impact = False
    if sync_result.snapshot_id is not None:
        if sync_result.status == "synced":
            should_run_impact = True
        elif sync_result.status == "already_exists":
            existing_snapshot = session.get(Snapshot, sync_result.snapshot_id)
            if (
                existing_snapshot is not None
                and existing_snapshot.impact_status in ("pending", "running", "failed")
            ):
                should_run_impact = True

    if should_run_impact and sync_result.snapshot_id is not None:
        try:
            llm = deps.resolve_llm()
            verifier = deps.resolve_verifier()
            impact = run_impact_for_snapshot(
                session,
                sync_result.snapshot_id,
                llm,
                embedder,
                verifier,
            )
            impact_summary = ImpactSummaryResponse(
                snapshot_id=impact.snapshot_id,
                candidates_checked=impact.candidates_checked,
                skipped_valid=impact.skipped_valid,
                auto_repaired=impact.auto_repaired,
                needs_review=impact.needs_review,
                stale_drafts=impact.stale_drafts,
                nli_calls=impact.nli_calls,
                llm_calls=impact.llm_calls,
            )
        except Exception as exc:
            logger.warning(
                "Impact analysis failed after sync for snapshot=%s (%s)",
                sync_result.snapshot_id,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    f"Sync succeeded for snapshot {sync_result.snapshot_id}, "
                    f"but impact analysis failed ({type(exc).__name__})"
                ),
            ) from None

    return SyncSourceResponse(
        source_id=source_id,
        snapshot_id=sync_result.snapshot_id,
        status=sync_result.status,
        diffs_created=sync_result.diffs_created,
        impact=impact_summary,
    )


@router.post("/ask", response_model=AnswerResponse)
def ask_endpoint(
    payload: AskRequest,
    session: Session = Depends(get_request_session),  # noqa: B008
    deps: AppDependencies = Depends(get_deps),  # noqa: B008
) -> AnswerResponse:
    answer = ask_verified(
        session,
        payload.question,
        deps.resolve_llm(),
        deps.resolve_embedder(),
        deps.resolve_verifier(),
        source_ids=payload.source_ids,
        as_of_version=payload.as_of_version,
    )
    return serialize_answer(session, answer)


@router.post("/verify-claims", response_model=VerifyClaimsResponse)
def verify_claims_endpoint(
    payload: VerifyClaimsRequest,
    session: Session = Depends(get_request_session),  # noqa: B008
    deps: AppDependencies = Depends(get_deps),  # noqa: B008
) -> VerifyClaimsResponse:
    verifier = deps.resolve_verifier()
    result = verify_draft_claims(
        session,
        payload.draft_text,
        deps.resolve_llm(),
        deps.resolve_embedder(),
        verifier,
        source_ids=payload.source_ids,
        track_for_drift=payload.track_for_drift,
        as_of_version=payload.as_of_version,
    )
    return serialize_draft_result(session, result, verifier_model=_get_verifier_model(verifier))


@router.get("/drift-inbox", response_model=DriftInboxResponse)
def drift_inbox_endpoint(
    status_filter: str | None = Query(default=None, alias="status"),  # noqa: B008
    source_id: uuid.UUID | None = Query(default=None),  # noqa: B008
    session: Session = Depends(get_request_session),  # noqa: B008
) -> DriftInboxResponse:
    try:
        return query_drift_inbox(session, source_id=source_id, status_filter=status_filter)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None


@router.post("/answers/{answer_id}/approve-candidate", response_model=AnswerResponse)
def approve_candidate_endpoint(
    answer_id: uuid.UUID,
    session: Session = Depends(get_request_session),  # noqa: B008
) -> AnswerResponse:
    try:
        promoted = approve_candidate(session, answer_id)
    except Exception as exc:
        raise _handle_review_error(exc) from None
    return serialize_answer(session, promoted)


@router.post("/answers/{answer_id}/keep-original", response_model=AnswerResponse)
def keep_original_endpoint(
    answer_id: uuid.UUID,
    session: Session = Depends(get_request_session),  # noqa: B008
) -> AnswerResponse:
    try:
        updated = keep_original(session, answer_id)
    except Exception as exc:
        raise _handle_review_error(exc) from None
    return serialize_answer(session, updated)


@router.post("/answers/{answer_id}/archive", response_model=AnswerResponse)
def archive_answer_endpoint(
    answer_id: uuid.UUID,
    session: Session = Depends(get_request_session),  # noqa: B008
) -> AnswerResponse:
    try:
        archived = archive_answer(session, answer_id)
    except Exception as exc:
        raise _handle_review_error(exc) from None
    return serialize_answer(session, archived)


@router.get("/health/sync-runs", response_model=SyncHealthResponse)
def sync_health_endpoint(
    limit: int = Query(default=50, ge=1, le=200),  # noqa: B008
    source_id: uuid.UUID | None = Query(default=None),  # noqa: B008
    session: Session = Depends(get_request_session),  # noqa: B008
) -> SyncHealthResponse:
    try:
        session.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Database health check failed (%s)", type(exc).__name__)
        return SyncHealthResponse(
            status="degraded",
            db_ok=False,
            sources_count=0,
            snapshots_count=0,
            total_runs=0,
            failed_runs=0,
            recent_runs=[],
        )

    sources_count = int(session.scalar(select(func.count()).select_from(Source)) or 0)
    snapshots_count = int(session.scalar(select(func.count()).select_from(Snapshot)) or 0)

    count_stmt = select(func.count()).select_from(SyncRun)
    failed_stmt = select(func.count()).select_from(SyncRun).where(SyncRun.status == "failed")
    runs_stmt = (
        select(SyncRun, Source.external_key, Snapshot.version_id)
        .join(Source, SyncRun.source_id == Source.id)
        .outerjoin(Snapshot, SyncRun.snapshot_id == Snapshot.id)
    )
    if source_id is not None:
        count_stmt = count_stmt.where(SyncRun.source_id == source_id)
        failed_stmt = failed_stmt.where(SyncRun.source_id == source_id)
        runs_stmt = runs_stmt.where(SyncRun.source_id == source_id)

    total_runs = int(session.scalar(count_stmt) or 0)
    failed_runs = int(session.scalar(failed_stmt) or 0)
    run_rows = session.execute(
        runs_stmt.order_by(SyncRun.started_at.desc(), SyncRun.id.desc()).limit(limit)
    ).all()

    latest_per_source_q = (
        select(
            SyncRun.id.label("run_id"),
            func.row_number()
            .over(
                partition_by=(SyncRun.source_id, SyncRun.stage),
                order_by=(SyncRun.started_at.desc(), SyncRun.id.desc()),
            )
            .label("rn"),
        )
    )
    if source_id is not None:
        latest_per_source_q = latest_per_source_q.where(SyncRun.source_id == source_id)
    latest_subq = latest_per_source_q.subquery()
    latest_failed = int(
        session.scalar(
            select(func.count())
            .select_from(SyncRun)
            .join(latest_subq, SyncRun.id == latest_subq.c.run_id)
            .where(latest_subq.c.rn == 1, SyncRun.status == "failed")
        )
        or 0
    )

    recent_runs = [
        SyncRunResponse(
            id=run.id,
            source_id=run.source_id,
            source_external_key=ext_key,
            snapshot_id=run.snapshot_id,
            snapshot_version=ver_id,
            stage=run.stage,
            status=run.status,
            sections_diffed=run.sections_diffed,
            candidates_found=run.candidates_found,
            nli_calls=run.nli_calls,
            llm_calls=run.llm_calls,
            duration_ms=run.duration_ms,
            error_message=_sanitize_sync_error(run.error_message),
            started_at=run.started_at,
            finished_at=run.finished_at,
        )
        for run, ext_key, ver_id in run_rows
    ]
    return SyncHealthResponse(
        status="degraded" if latest_failed > 0 else "ok",
        db_ok=True,
        sources_count=sources_count,
        snapshots_count=snapshots_count,
        total_runs=total_runs,
        failed_runs=failed_runs,
        recent_runs=recent_runs,
    )


@router.get("/benchmarks/latest")
def benchmarks_latest_endpoint(
    deps: AppDependencies = Depends(get_deps),  # noqa: B008
) -> dict[str, Any]:
    results_path = deps.benchmark_results_path
    if not results_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No benchmark results found. Run: python -m evals.runner --mode smoke --mock",
        )
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read benchmark results file (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Benchmark results file is unreadable",
        ) from None
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Benchmark results file must contain a JSON object",
        )
    return data
