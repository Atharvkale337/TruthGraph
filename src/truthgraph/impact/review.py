from __future__ import annotations

import uuid

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from truthgraph.db.models import (
    Answer,
    CandidateRepair,
    Claim,
    ClaimEvidence,
    InvalidationEvent,
    Section,
)
from truthgraph.domain.state_machine import (
    AnswerStatus,
    InvalidStateTransitionError,
    transition_answer_status,
)


def _get_latest_candidate(session: Session, answer_id: uuid.UUID) -> CandidateRepair | None:
    return session.scalars(
        select(CandidateRepair)
        .where(CandidateRepair.answer_id == answer_id)
        .order_by(CandidateRepair.created_at.desc(), CandidateRepair.id.desc())
        .limit(1)
    ).first()


def _get_latest_event_snapshot_id(session: Session, answer_id: uuid.UUID) -> uuid.UUID | None:
    return session.scalars(
        select(InvalidationEvent.snapshot_id)
        .where(InvalidationEvent.answer_id == answer_id)
        .order_by(InvalidationEvent.created_at.desc(), InvalidationEvent.id.desc())
        .limit(1)
    ).first()


def _get_latest_evidence_snapshot_id(session: Session, answer_id: uuid.UUID) -> uuid.UUID | None:
    return session.scalars(
        select(Section.snapshot_id)
        .join(ClaimEvidence, ClaimEvidence.section_id == Section.id)
        .join(Claim, Claim.id == ClaimEvidence.claim_id)
        .where(Claim.answer_id == answer_id)
        .limit(1)
    ).first()


def approve_candidate(session: Session, answer_id: uuid.UUID) -> Answer:
    """Promote a `needs_review` candidate repair to `verified_override` and supersede the old."""
    old_answer = session.get(Answer, answer_id)
    if old_answer is None:
        raise ValueError(f"Answer not found: {answer_id}")

    old_status = AnswerStatus(old_answer.status)
    if old_status != AnswerStatus.NEEDS_REVIEW:
        raise InvalidStateTransitionError(old_status, AnswerStatus.VERIFIED_OVERRIDE)

    candidate = _get_latest_candidate(session, answer_id)
    if candidate is None:
        raise ValueError(f"No pending candidate repair for answer {answer_id}")
    if not candidate.candidate_text.strip():
        raise ValueError(f"Candidate repair for answer {answer_id} has empty candidate_text")

    new_old_status = transition_answer_status(old_status, AnswerStatus.SUPERSEDED)
    snapshot_id = candidate.snapshot_id

    promoted = Answer(
        artifact_type=old_answer.artifact_type,
        question=old_answer.question,
        temporal_intent=old_answer.temporal_intent,
        as_of_version_id=old_answer.as_of_version_id,
        answer_text=candidate.candidate_text,
        status=AnswerStatus.VERIFIED_OVERRIDE.value,
        is_auto_repaired=False,
        parent_answer_id=old_answer.id,
        suppressed_snapshot_id=snapshot_id,
    )
    session.add(promoted)
    session.flush()

    old_claims = list(
        session.scalars(
            select(Claim)
            .where(Claim.answer_id == old_answer.id)
            .order_by(Claim.claim_index.asc(), Claim.id.asc())
        ).all()
    )

    extra_section_ids = list(dict.fromkeys(candidate.conflicting_section_ids or ()))
    extra_sections: list[Section] = []
    preferred_by_source_key: dict[tuple[uuid.UUID, str], Section] = {}
    if extra_section_ids:
        loaded_extras = list(
            session.scalars(select(Section).where(Section.id.in_(extra_section_ids))).all()
        )
        extras_by_id = {sec.id: sec for sec in loaded_extras}
        for sec_id in extra_section_ids:
            sec = extras_by_id.get(sec_id)
            if sec is None:
                continue
            extra_sections.append(sec)
            key_pair = (sec.source_id, sec.section_key)
            existing_pref = preferred_by_source_key.get(key_pair)
            if existing_pref is None or (sec.is_current and not existing_pref.is_current):
                preferred_by_source_key[key_pair] = sec

    old_evidence_by_claim: dict[uuid.UUID, list[ClaimEvidence]] = {}
    unresolved_keys: dict[uuid.UUID, set[str]] = {}
    for old_claim in old_claims:
        ev_rows = list(
            session.scalars(
                select(ClaimEvidence).where(ClaimEvidence.claim_id == old_claim.id)
            ).all()
        )
        old_evidence_by_claim[old_claim.id] = ev_rows
        for ev in ev_rows:
            key_pair = (ev.source_id, ev.section_key)
            if key_pair not in preferred_by_source_key:
                unresolved_keys.setdefault(ev.source_id, set()).add(ev.section_key)

    # Prefer the current active section over a superseded v1 citation when conflict IDs omit it.
    for ev_source_id, sec_keys in unresolved_keys.items():
        current_rows = list(
            session.scalars(
                select(Section).where(
                    Section.source_id == ev_source_id,
                    Section.section_key.in_(sec_keys),
                    Section.is_current.is_(True),
                )
            ).all()
        )
        for sec in current_rows:
            preferred_by_source_key[(sec.source_id, sec.section_key)] = sec

    attached_source_keys: set[tuple[uuid.UUID, str]] = set()
    first_verifiable_claim_id: uuid.UUID | None = None

    for old_claim in old_claims:
        new_claim = Claim(
            answer_id=promoted.id,
            claim_index=old_claim.claim_index,
            claim_type=old_claim.claim_type,
            claim_text=old_claim.claim_text,
            embedding=list(old_claim.embedding) if old_claim.embedding is not None else None,
            entities=list(old_claim.entities),
            verification_status="human_override",
            nli_score=old_claim.nli_score,
            verifier_model="human_override",
            thresholds_version=old_claim.thresholds_version,
        )
        session.add(new_claim)
        session.flush()
        if first_verifiable_claim_id is None and old_claim.claim_type != "non_verifiable":
            first_verifiable_claim_id = new_claim.id

        claim_seen_keys: set[tuple[uuid.UUID, str]] = set()
        for ev in old_evidence_by_claim[old_claim.id]:
            key_pair = (ev.source_id, ev.section_key)
            if key_pair in claim_seen_keys:
                continue
            claim_seen_keys.add(key_pair)
            attached_source_keys.add(key_pair)
            target_sec = preferred_by_source_key.get(key_pair)
            session.add(
                ClaimEvidence(
                    claim_id=new_claim.id,
                    section_id=target_sec.id if target_sec is not None else ev.section_id,
                    section_key=(
                        target_sec.section_key if target_sec is not None else ev.section_key
                    ),
                    source_id=target_sec.source_id if target_sec is not None else ev.source_id,
                    relation="human_override",
                    nli_label="human_override",
                    nli_score=0.0,
                    verifier_model="human_override",
                )
            )

    missing_extras: list[Section] = []
    seen_extra_keys: set[tuple[uuid.UUID, str]] = set()
    for sec in extra_sections:
        key_pair = (sec.source_id, sec.section_key)
        if key_pair in attached_source_keys or key_pair in seen_extra_keys:
            continue
        seen_extra_keys.add(key_pair)
        missing_extras.append(preferred_by_source_key.get(key_pair, sec))

    if missing_extras:
        anchor_claim_id = first_verifiable_claim_id
        if anchor_claim_id is None:
            anchor_claim = Claim(
                answer_id=promoted.id,
                claim_index=len(old_claims),
                claim_type="verifiable_fact",
                claim_text=candidate.candidate_text,
                embedding=None,
                entities=[],
                verification_status="human_override",
                nli_score=0.0,
                verifier_model="human_override",
                thresholds_version="human_override",
            )
            session.add(anchor_claim)
            session.flush()
            anchor_claim_id = anchor_claim.id

        for sec in missing_extras:
            session.add(
                ClaimEvidence(
                    claim_id=anchor_claim_id,
                    section_id=sec.id,
                    section_key=sec.section_key,
                    source_id=sec.source_id,
                    relation="human_override",
                    nli_label="human_override",
                    nli_score=0.0,
                    verifier_model="human_override",
                )
            )

    old_answer.status = new_old_status.value
    session.execute(delete(CandidateRepair).where(CandidateRepair.answer_id == answer_id))
    session.add(
        InvalidationEvent(
            snapshot_id=snapshot_id,
            answer_id=old_answer.id,
            trigger_type="human_approve_candidate",
            reason="Human approved candidate repair",
            old_status=old_status.value,
            new_status=new_old_status.value,
            nli_calls_used=0,
            llm_calls_used=0,
        )
    )
    session.commit()
    return promoted


def keep_original(session: Session, answer_id: uuid.UUID) -> Answer:
    """Keep a `needs_review` answer as `verified_override` and suppress its triggering snapshot."""
    answer = session.get(Answer, answer_id)
    if answer is None:
        raise ValueError(f"Answer not found: {answer_id}")

    old_status = AnswerStatus(answer.status)
    new_status = transition_answer_status(old_status, AnswerStatus.VERIFIED_OVERRIDE)

    candidate = _get_latest_candidate(session, answer_id)
    snapshot_id = (
        candidate.snapshot_id
        if candidate is not None
        else _get_latest_event_snapshot_id(session, answer_id)
    )
    if snapshot_id is None:
        raise ValueError(f"No triggering snapshot found for answer {answer_id}")

    answer.status = new_status.value
    answer.suppressed_snapshot_id = snapshot_id
    session.execute(delete(CandidateRepair).where(CandidateRepair.answer_id == answer_id))
    session.add(
        InvalidationEvent(
            snapshot_id=snapshot_id,
            answer_id=answer.id,
            trigger_type="human_keep_original",
            reason="Human kept original answer and suppressed alert for triggering snapshot",
            old_status=old_status.value,
            new_status=new_status.value,
            nli_calls_used=0,
            llm_calls_used=0,
        )
    )
    session.commit()
    return answer


def archive_answer(session: Session, answer_id: uuid.UUID) -> Answer:
    """Transition an answer to `archived`, delete pending candidates, and log the event."""
    answer = session.get(Answer, answer_id)
    if answer is None:
        raise ValueError(f"Answer not found: {answer_id}")

    old_status = AnswerStatus(answer.status)
    new_status = transition_answer_status(old_status, AnswerStatus.ARCHIVED)

    candidate = _get_latest_candidate(session, answer_id)
    snapshot_id = (
        candidate.snapshot_id
        if candidate is not None
        else _get_latest_event_snapshot_id(session, answer_id)
    )
    if snapshot_id is None:
        snapshot_id = _get_latest_evidence_snapshot_id(session, answer_id)

    answer.status = new_status.value
    session.execute(delete(CandidateRepair).where(CandidateRepair.answer_id == answer_id))
    if snapshot_id is not None:
        session.add(
            InvalidationEvent(
                snapshot_id=snapshot_id,
                answer_id=answer.id,
                trigger_type="human_archive",
                reason="Answer archived by human reviewer",
                old_status=old_status.value,
                new_status=new_status.value,
                nli_calls_used=0,
                llm_calls_used=0,
            )
        )
    session.commit()
    return answer
