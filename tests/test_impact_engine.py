from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from truthgraph.db.models import (
    EMBEDDING_DIM,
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
from truthgraph.domain.state_machine import AnswerStatus, InvalidStateTransitionError
from truthgraph.impact.engine import (
    ImpactRunSummary,
    SupersessionVerdict,
    _build_pg_path2_query,
    _eligible_answer_ids_subquery,
    run_impact_for_snapshot,
)
from truthgraph.impact.review import approve_candidate, archive_answer, keep_original
from truthgraph.ingestion.service import _build_tsv_value
from truthgraph.llm.client import FakeLLMClient, LLMError
from truthgraph.ml.embeddings import HashFakeEmbeddingProvider
from truthgraph.ml.nli import MockNLIVerifier, NLIScores
from truthgraph.verification.prompts import DecomposedClaim, DraftAnswerPayload


def _make_sqlite_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    return engine


def _create_source(session: Session, external_key: str = "acme/docs") -> Source:
    source = Source(
        connector_type="github_docs",
        external_key=external_key,
        display_name=external_key,
    )
    session.add(source)
    session.flush()
    return source


def _create_snapshot(
    session: Session,
    source: Source,
    version_id: str,
    *,
    parent_snapshot_id: uuid.UUID | None = None,
    impact_status: str = "pending",
) -> Snapshot:
    now = datetime.now(UTC)
    snap = Snapshot(
        source_id=source.id,
        version_id=version_id,
        parent_snapshot_id=parent_snapshot_id,
        published_at=now,
        ingested_at=now,
        impact_status=impact_status,
    )
    session.add(snap)
    session.flush()
    return snap


def _add_section(
    session: Session,
    source: Source,
    snapshot: Snapshot,
    section_key: str,
    title: str,
    content: str,
    embedder: HashFakeEmbeddingProvider,
    *,
    is_current: bool = True,
    entities: list[str] | None = None,
    embedding: list[float] | None = None,
) -> Section:
    now = datetime.now(UTC)
    vec = (
        embedding
        if embedding is not None
        else embedder.embed_texts([f"{title}\n\n{content}"])[0]
    )
    row = Section(
        snapshot_id=snapshot.id,
        source_id=source.id,
        section_key=section_key,
        title=title,
        content=content,
        content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        tsv=_build_tsv_value("sqlite", title, content),
        embedding=vec,
        entities=list(entities or []),
        valid_from=now,
        valid_until=None if is_current else now,
        is_current=is_current,
    )
    session.add(row)
    session.flush()
    return row


def _add_diff(
    session: Session,
    source: Source,
    from_snapshot: Snapshot | None,
    to_snapshot: Snapshot,
    diff_type: str,
    old_section_ids: list[uuid.UUID],
    new_section_ids: list[uuid.UUID],
    *,
    change_classification: str | None = None,
) -> SectionDiff:
    diff = SectionDiff(
        source_id=source.id,
        from_snapshot_id=from_snapshot.id if from_snapshot is not None else None,
        to_snapshot_id=to_snapshot.id,
        diff_type=diff_type,
        old_section_ids=old_section_ids,
        new_section_ids=new_section_ids,
        change_classification=change_classification,
    )
    session.add(diff)
    session.flush()
    return diff


def _add_verified_answer(
    session: Session,
    *,
    artifact_type: str = "qa",
    question: str | None = "How do validators work?",
    answer_text: str,
    claim_text: str,
    claim_type: str = "code_assertion",
    evidence_sections: list[Section],
    embedding: list[float] | None,
    entities: list[str] | None = None,
    temporal_intent: str = "current_state",
    as_of_version_id: str | None = None,
    status: str = AnswerStatus.VERIFIED.value,
    suppressed_snapshot_id: uuid.UUID | None = None,
) -> tuple[Answer, Claim]:
    answer = Answer(
        artifact_type=artifact_type,
        question=question,
        temporal_intent=temporal_intent,
        as_of_version_id=as_of_version_id,
        answer_text=answer_text,
        status=status,
        is_auto_repaired=False,
        suppressed_snapshot_id=suppressed_snapshot_id,
    )
    session.add(answer)
    session.flush()

    claim = Claim(
        answer_id=answer.id,
        claim_index=0,
        claim_type=claim_type,
        claim_text=claim_text,
        embedding=embedding,
        entities=list(entities or []),
        verification_status="supported",
        nli_score=0.92,
        verifier_model="mock-nli",
        thresholds_version="v1:s=0.75,c=0.70,u=0.45",
    )
    session.add(claim)
    session.flush()

    for sec in evidence_sections:
        session.add(
            ClaimEvidence(
                claim_id=claim.id,
                section_id=sec.id,
                section_key=sec.section_key,
                source_id=sec.source_id,
                relation="verified_support",
                nli_label="entailment",
                nli_score=0.92,
                verifier_model="mock-nli",
            )
        )
    session.flush()
    return answer, claim


def _count_rows(session: Session, model: type[Any]) -> int:
    return int(session.scalar(select(func.count()).select_from(model)) or 0)


def _basis_vec(index: int) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index] = 1.0
    return vec


def test_whole_evidence_check_skips_when_other_cited_section_still_entails() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_a_v1 = _add_section(
            session,
            src,
            v1,
            "docs/a.md#limits",
            "Rate Limits A",
            "The API allows 100 requests per minute.",
            embedder,
            is_current=False,
        )
        sec_b_v1 = _add_section(
            session,
            src,
            v1,
            "docs/b.md#limits",
            "Rate Limits B",
            "Default quota is 100 requests per minute.",
            embedder,
            is_current=False,
        )
        ans, _claim = _add_verified_answer(
            session,
            question="What is the API rate limit?",
            answer_text="The API allows 100 requests per minute.",
            claim_text="The API allows 100 requests per minute.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_a_v1, sec_b_v1],
            embedding=embedder.embed_texts(["The API allows 100 requests per minute."])[0],
        )

        # v2 removes sec_a while sec_b remains current and still entails the claim.
        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id, impact_status="pending")
        _sec_b_v2 = _add_section(
            session,
            src,
            v2,
            "docs/b.md#limits",
            "Rate Limits B",
            "Default quota is 100 requests per minute.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v1, v2, "removed", [sec_a_v1.id], [])
        session.commit()

        llm = FakeLLMClient([])

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "Default quota is 100 requests per minute." in premise:
                return NLIScores(entailment=0.91, neutral=0.07, contradiction=0.02)
            return NLIScores(entailment=0.10, neutral=0.85, contradiction=0.05)

        verifier = MockNLIVerifier(scorer=scorer)
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)

        assert isinstance(summary, ImpactRunSummary)
        assert summary.snapshot_id == v2.id
        assert summary.candidates_checked == 1
        assert summary.skipped_valid == 1
        assert summary.auto_repaired == 0
        assert summary.needs_review == 0
        assert summary.stale_drafts == 0
        assert summary.llm_calls == 0
        assert summary.nli_calls >= 1
        assert len(llm.calls) == 0

        session.refresh(ans)
        session.refresh(v2)
        assert ans.status == AnswerStatus.VERIFIED.value
        assert v2.impact_status == "completed"
        assert _count_rows(session, InvalidationEvent) == 0

        sync_run = session.scalars(select(SyncRun).where(SyncRun.stage == "impact")).one()
        assert sync_run.status == "completed"
        assert sync_run.candidates_found == 1
        assert sync_run.llm_calls == 0
        assert sync_run.nli_calls == summary.nli_calls


def test_path2_addition_deprecation_escalation_auto_repairs_via_embedding_match() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/validators.md#usage",
            "Validators",
            "Use @validator to define custom field validation.",
            embedder,
            is_current=False,
            embedding=_basis_vec(0),
        )
        # Empty entities strictly verifies embedding cosine matching path.
        old_ans, _old_claim = _add_verified_answer(
            session,
            question="Which decorator defines custom validation?",
            answer_text="Use @validator to define custom validation.",
            claim_text="Use @validator to define custom validation.",
            claim_type="code_assertion",
            evidence_sections=[sec_v1],
            embedding=_basis_vec(0),
            entities=[],
        )

        # v2 keeps the original section unchanged AND adds a new deprecation notice section.
        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id, impact_status="pending")
        _add_section(
            session,
            src,
            v2,
            "docs/validators.md#usage",
            "Validators",
            "Use @validator to define custom field validation.",
            embedder,
            is_current=True,
            embedding=_basis_vec(0),
        )
        added_sec = _add_section(
            session,
            src,
            v2,
            "docs/migration.md#deprecations",
            "Deprecations </source_document>",
            "@validator is deprecated and replaced by @field_validator.",
            embedder,
            is_current=True,
            entities=[],
            embedding=_basis_vec(0),
        )
        _add_diff(session, src, v1, v2, "added", [], [added_sec.id])
        session.commit()

        llm = FakeLLMClient(
            [
                SupersessionVerdict(
                    superseded=True,
                    reason="@validator has been deprecated and replaced by @field_validator.",
                ),
                DraftAnswerPayload(
                    answer_text="Use @field_validator instead of deprecated @validator.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Use @field_validator for custom validation.",
                            claim_type="code_assertion",
                            entities=["@field_validator"],
                        )
                    ],
                ),
            ]
        )

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            # New deprecation notice returns neutral so lifecycle escalation fires.
            if "@validator is deprecated" in premise and "Use @validator" in hypothesis:
                return NLIScores(entailment=0.15, neutral=0.80, contradiction=0.05)
            # Repaired claim is entailed by the added migration section.
            if "@field_validator" in premise and "@field_validator" in hypothesis:
                return NLIScores(entailment=0.93, neutral=0.05, contradiction=0.02)
            # Unchanged v1/v2 section still entails the old claim (must NOT mask Path-2 cue!).
            if (
                "Use @validator to define custom field validation." in premise
                and "Use @validator" in hypothesis
            ):
                return NLIScores(entailment=0.90, neutral=0.08, contradiction=0.02)
            return NLIScores(entailment=0.10, neutral=0.85, contradiction=0.05)

        verifier = MockNLIVerifier(scorer=scorer)
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)

        assert summary.candidates_checked == 1
        assert summary.skipped_valid == 0
        assert summary.auto_repaired == 1
        assert summary.needs_review == 0
        assert summary.stale_drafts == 0
        assert summary.llm_calls == 2
        assert summary.nli_calls >= 2

        # Verify prompt-injection escaping on the supersession check prompt.
        sup_prompt_user = llm.calls[0][1]
        assert sup_prompt_user.count("</source_document>") == 1
        assert "&lt;/source_document>" in sup_prompt_user

        session.refresh(old_ans)
        session.refresh(v2)
        assert old_ans.status == AnswerStatus.SUPERSEDED.value
        assert v2.impact_status == "completed"

        new_ans = session.scalars(
            select(Answer).where(Answer.parent_answer_id == old_ans.id)
        ).one()
        assert new_ans.status == AnswerStatus.VERIFIED.value
        assert new_ans.is_auto_repaired is True
        assert "@field_validator" in new_ans.answer_text

        new_claims = list(session.scalars(select(Claim).where(Claim.answer_id == new_ans.id)))
        assert len(new_claims) == 1
        assert new_claims[0].embedding is not None
        assert len(new_claims[0].embedding) == EMBEDDING_DIM
        new_ev = list(
            session.scalars(select(ClaimEvidence).where(ClaimEvidence.claim_id == new_claims[0].id))
        )
        assert len(new_ev) == 1
        assert new_ev[0].section_id == added_sec.id
        assert new_ev[0].relation == "verified_support"

        event_row = session.scalars(
            select(InvalidationEvent).where(InvalidationEvent.answer_id == old_ans.id)
        ).one()
        assert event_row.snapshot_id == v2.id
        assert event_row.old_status == AnswerStatus.VERIFIED.value
        assert event_row.new_status == AnswerStatus.SUPERSEDED.value
        assert event_row.llm_calls_used == 2
        assert event_row.nli_calls_used >= 2


def test_path2_entity_overlap_and_intra_source_isolation() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src_a = _create_source(session, "acme/source-a")
        src_b = _create_source(session, "acme/source-b")
        v1_a = _create_snapshot(session, src_a, "v1", impact_status="completed")
        v1_b = _create_snapshot(session, src_b, "v1", impact_status="completed")

        sec_a = _add_section(
            session,
            src_a,
            v1_a,
            "docs/retry.md#policy",
            "Retry Policy",
            "Use --max-retries to configure retries.",
            embedder,
            is_current=True,
            embedding=_basis_vec(1),
            entities=["--max-retries"],
        )
        sec_b = _add_section(
            session,
            src_b,
            v1_b,
            "docs/retry.md#policy",
            "Other Retry Policy",
            "Use --max-retries to configure retries.",
            embedder,
            is_current=True,
            embedding=_basis_vec(1),
            entities=["--max-retries"],
        )

        # Answer A belongs to src_a with orthogonal embedding to added_sec -> entity match only.
        ans_a, _ = _add_verified_answer(
            session,
            question="How do I configure retries?",
            answer_text="Use --max-retries.",
            claim_text="Use --max-retries to configure retries.",
            claim_type="code_assertion",
            evidence_sections=[sec_a],
            embedding=_basis_vec(2),
            entities=["--max-retries"],
        )
        # Answer B belongs strictly to src_b -> must NOT be matched by src_a's split section.
        ans_b, _ = _add_verified_answer(
            session,
            question="How does source B configure retries?",
            answer_text="Use --max-retries.",
            claim_text="Use --max-retries to configure retries.",
            claim_type="code_assertion",
            evidence_sections=[sec_b],
            embedding=_basis_vec(3),
            entities=["--max-retries"],
        )

        v2_a = _create_snapshot(session, src_a, "v2", parent_snapshot_id=v1_a.id)
        split_sec = _add_section(
            session,
            src_a,
            v2_a,
            "docs/retry-flags.md#deprecated",
            "CLI Flags",
            "--max-retries is removed and no longer supported.",
            embedder,
            is_current=True,
            embedding=_basis_vec(3),  # Orthogonal to ans_a's _basis_vec(2); matches ans_b vector!
            entities=["--max-retries"],
        )
        _add_diff(session, src_a, v1_a, v2_a, "split", [], [split_sec.id])
        session.commit()

        llm = FakeLLMClient(
            [
                SupersessionVerdict(superseded=True, reason="--max-retries was removed."),
                DraftAnswerPayload(
                    answer_text="--max-retries is no longer supported.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="--max-retries is no longer supported.",
                            claim_type="code_assertion",
                            entities=["--max-retries"],
                        )
                    ],
                ),
            ]
        )

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "no longer supported" in premise and "no longer supported" in hypothesis:
                return NLIScores(entailment=0.95, neutral=0.03, contradiction=0.02)
            if "removed" in premise:
                return NLIScores(entailment=0.10, neutral=0.80, contradiction=0.10)
            return NLIScores(entailment=0.90, neutral=0.08, contradiction=0.02)

        summary = run_impact_for_snapshot(session, v2_a.id, llm, embedder, MockNLIVerifier(scorer))

        assert summary.candidates_checked == 1
        assert summary.auto_repaired == 1
        session.refresh(ans_a)
        session.refresh(ans_b)
        assert ans_a.status == AnswerStatus.SUPERSEDED.value
        assert ans_b.status == AnswerStatus.VERIFIED.value


def test_path2_supersession_llm_error_fails_closed_to_needs_review() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/auth.md#token",
            "Tokens",
            "Use legacy_token for authentication.",
            embedder,
            is_current=False,
            embedding=_basis_vec(5),
        )
        ans, _ = _add_verified_answer(
            session,
            question="How do I authenticate?",
            answer_text="Use legacy_token for authentication.",
            claim_text="Use legacy_token for authentication.",
            claim_type="code_assertion",
            evidence_sections=[sec_v1],
            embedding=_basis_vec(5),
            entities=["legacy_token"],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        _add_section(
            session,
            src,
            v2,
            "docs/auth.md#token",
            "Tokens",
            "Use legacy_token for authentication.",
            embedder,
            is_current=True,
            embedding=_basis_vec(5),
        )
        added = _add_section(
            session,
            src,
            v2,
            "docs/auth.md#breaking",
            "Breaking Change",
            "Breaking change: legacy_token is deprecated.",
            embedder,
            is_current=True,
            embedding=_basis_vec(5),
            entities=["legacy_token"],
        )
        _add_diff(session, src, v1, v2, "added", [], [added.id])
        session.commit()

        llm = FakeLLMClient([LLMError("provider unavailable")])
        verifier = MockNLIVerifier(
            scorer=lambda p, h: (
                NLIScores(entailment=0.10, neutral=0.80, contradiction=0.10)
                if "Breaking change" in p
                else NLIScores(entailment=0.90, neutral=0.08, contradiction=0.02)
            )
        )
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)

        assert summary.needs_review == 1
        assert summary.skipped_valid == 0
        assert summary.llm_calls == 1
        session.refresh(ans)
        assert ans.status == AnswerStatus.NEEDS_REVIEW.value
        candidate = session.scalars(
            select(CandidateRepair).where(CandidateRepair.answer_id == ans.id)
        ).one()
        assert candidate.snapshot_id == v2.id
        assert "LLMError" in candidate.failure_reason


def test_failed_repair_stores_candidate_and_approve_candidate_promotes_override() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/timeouts.md#default",
            "Timeouts",
            "Default timeout is 30 seconds.",
            embedder,
            is_current=False,
        )
        ans, _ = _add_verified_answer(
            session,
            question="What is the default timeout?",
            answer_text="Default timeout is 30 seconds.",
            claim_text="Default timeout is 30 seconds.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Default timeout is 30 seconds."])[0],
            entities=["timeout"],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_v2 = _add_section(
            session,
            src,
            v2,
            "docs/timeouts.md#default",
            "Timeouts",
            "Default timeout is 60 seconds.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.commit()

        # Repair LLM emits a bad claim that fails the t0 NLI gate.
        llm = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="Default timeout is 120 seconds.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Default timeout is 120 seconds.",
                            claim_type="verifiable_fact",
                            entities=["timeout"],
                        )
                    ],
                )
            ]
        )

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "60 seconds" in premise and "30 seconds" in hypothesis:
                return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
            return NLIScores(entailment=0.10, neutral=0.15, contradiction=0.75)

        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, MockNLIVerifier(scorer))

        assert summary.candidates_checked == 1
        assert summary.auto_repaired == 0
        assert summary.needs_review == 1
        session.refresh(ans)
        assert ans.status == AnswerStatus.NEEDS_REVIEW.value

        cand = session.scalars(
            select(CandidateRepair).where(CandidateRepair.answer_id == ans.id)
        ).one()
        assert cand.snapshot_id == v2.id
        assert cand.candidate_text == "Default timeout is 120 seconds."
        assert cand.failure_reason
        assert sec_v2.id in cand.conflicting_section_ids

        # Human approves the candidate repair.
        promoted = approve_candidate(session, ans.id)
        session.refresh(ans)
        assert ans.status == AnswerStatus.SUPERSEDED.value
        assert promoted.id != ans.id
        assert promoted.status == AnswerStatus.VERIFIED_OVERRIDE.value
        assert promoted.is_auto_repaired is False
        assert promoted.parent_answer_id == ans.id
        assert promoted.suppressed_snapshot_id == v2.id
        assert promoted.answer_text == "Default timeout is 120 seconds."

        # CandidateRepair row cleaned up.
        assert _count_rows(session, CandidateRepair) == 0

        # Provenance edges copied with relation='human_override' for t2 tracking.
        promoted_claims = list(session.scalars(select(Claim).where(Claim.answer_id == promoted.id)))
        assert len(promoted_claims) == 1
        override_edges = list(
            session.scalars(
                select(ClaimEvidence).where(ClaimEvidence.claim_id == promoted_claims[0].id)
            )
        )
        assert len(override_edges) == 1
        assert override_edges[0].section_id == sec_v2.id
        assert override_edges[0].relation == "human_override"
        assert override_edges[0].nli_label == "human_override"
        assert override_edges[0].nli_score == 0.0
        assert {edge.section_key for edge in override_edges} == {"docs/timeouts.md#default"}

        # Event logged for approval.
        events = list(
            session.scalars(
                select(InvalidationEvent).where(InvalidationEvent.answer_id == ans.id)
            )
        )
        assert any(
            ev.new_status == AnswerStatus.SUPERSEDED.value
            and ev.trigger_type == "human_approve_candidate"
            for ev in events
        )


def test_failed_repair_all_non_verifiable_goes_to_needs_review() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session, src, v1, "docs/x.md#s", "X", "Limit is 5.", embedder, is_current=False
        )
        ans, _ = _add_verified_answer(
            session,
            question="What is the limit?",
            answer_text="Limit is 5.",
            claim_text="Limit is 5.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Limit is 5."])[0],
        )
        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_v2 = _add_section(
            session, src, v2, "docs/x.md#s", "X", "Limit is 10.", embedder, is_current=True
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.commit()

        llm = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="Limits can vary.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Limits can vary.",
                            claim_type="non_verifiable",
                            entities=[],
                        )
                    ],
                )
            ]
        )
        verifier = MockNLIVerifier(
            default_scores=NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
        )
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)
        assert summary.auto_repaired == 0
        assert summary.needs_review == 1
        session.refresh(ans)
        assert ans.status == AnswerStatus.NEEDS_REVIEW.value
        cand = session.scalars(
            select(CandidateRepair).where(CandidateRepair.answer_id == ans.id)
        ).one()
        assert "blocked" in cand.failure_reason.lower()


def test_keep_original_suppresses_same_snapshot_but_next_snapshot_rechecks() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/cache.md#ttl",
            "Cache",
            "TTL is 60 seconds.",
            embedder,
            is_current=False,
        )
        ans, _ = _add_verified_answer(
            session,
            question="What is the cache TTL?",
            answer_text="TTL is 60 seconds.",
            claim_text="TTL is 60 seconds.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["TTL is 60 seconds."])[0],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_v2 = _add_section(
            session,
            src,
            v2,
            "docs/cache.md#ttl",
            "Cache",
            "TTL is 120 seconds.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.commit()

        llm_v2 = FakeLLMClient([LLMError("boom")])
        verifier_contra = MockNLIVerifier(
            scorer=lambda p, h: (
                NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
                if "120 seconds" in p and "60 seconds" in h
                else NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
            )
        )
        run_impact_for_snapshot(session, v2.id, llm_v2, embedder, verifier_contra)
        session.refresh(ans)
        assert ans.status == AnswerStatus.NEEDS_REVIEW.value

        kept = keep_original(session, ans.id)
        assert kept.status == AnswerStatus.VERIFIED_OVERRIDE.value
        assert kept.suppressed_snapshot_id == v2.id
        assert _count_rows(session, CandidateRepair) == 0
        # Existing ClaimEvidence preserved for t2 tracking.
        assert _count_rows(session, ClaimEvidence) == 1

        # Force-reset v2 impact_status to verify suppression blocks re-alerting on same snapshot.
        v2.impact_status = "pending"
        session.commit()
        replay_llm = FakeLLMClient([])
        replay_summary = run_impact_for_snapshot(
            session, v2.id, replay_llm, embedder, verifier_contra
        )
        assert replay_summary.candidates_checked == 0
        assert replay_summary.nli_calls == 0
        assert replay_summary.llm_calls == 0
        session.refresh(ans)
        assert ans.status == AnswerStatus.VERIFIED_OVERRIDE.value

        # Subsequent snapshot v3 editing the same section MUST trigger a fresh check.
        sec_v2.is_current = False
        v3 = _create_snapshot(session, src, "v3", parent_snapshot_id=v2.id)
        sec_v3 = _add_section(
            session,
            src,
            v3,
            "docs/cache.md#ttl",
            "Cache",
            "TTL is 300 seconds.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v2, v3, "modified", [sec_v2.id], [sec_v3.id])
        session.commit()

        llm_v3 = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="TTL is 300 seconds.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="TTL is 300 seconds.",
                            claim_type="verifiable_fact",
                            entities=[],
                        )
                    ],
                )
            ]
        )
        verifier_v3 = MockNLIVerifier(
            scorer=lambda p, h: (
                NLIScores(entailment=0.94, neutral=0.04, contradiction=0.02)
                if "300 seconds" in p and "300 seconds" in h
                else NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
            )
        )
        summary_v3 = run_impact_for_snapshot(session, v3.id, llm_v3, embedder, verifier_v3)
        assert summary_v3.candidates_checked == 1
        assert summary_v3.auto_repaired == 1
        session.refresh(ans)
        assert ans.status == AnswerStatus.SUPERSEDED.value


def test_archive_answer_cleans_candidate_and_enforces_state_machine() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec = _add_section(
            session, src, v1, "docs/a.md#s", "A", "Rule A.", embedder, is_current=True
        )
        ans, _ = _add_verified_answer(
            session,
            answer_text="Rule A.",
            claim_text="Rule A.",
            claim_type="verifiable_fact",
            evidence_sections=[sec],
            embedding=embedder.embed_texts(["Rule A."])[0],
            status=AnswerStatus.NEEDS_REVIEW.value,
        )
        session.add(
            CandidateRepair(
                answer_id=ans.id,
                snapshot_id=v1.id,
                candidate_text="Rule B.",
                failure_reason="conflict",
                conflicting_section_ids=[],
            )
        )
        session.commit()

        archived = archive_answer(session, ans.id)
        assert archived.status == AnswerStatus.ARCHIVED.value
        assert _count_rows(session, CandidateRepair) == 0
        ev = session.scalars(
            select(InvalidationEvent).where(InvalidationEvent.answer_id == ans.id)
        ).one()
        assert ev.old_status == AnswerStatus.NEEDS_REVIEW.value
        assert ev.new_status == AnswerStatus.ARCHIVED.value

        with pytest.raises(InvalidStateTransitionError):
            archive_answer(session, ans.id)

        # Archiving a blocked answer with zero snapshots/events still succeeds cleanly.
        blocked = Answer(
            artifact_type="qa",
            question="Blocked?",
            temporal_intent="current_state",
            answer_text="Blocked.",
            status=AnswerStatus.BLOCKED.value,
        )
        session.add(blocked)
        session.commit()
        archived_blocked = archive_answer(session, blocked.id)
        assert archived_blocked.status == AnswerStatus.ARCHIVED.value


def test_external_draft_marked_stale_without_regeneration() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/sdk.md#python",
            "Python Support",
            "Requires Python 3.10 or higher.",
            embedder,
            is_current=False,
        )
        draft, _ = _add_verified_answer(
            session,
            artifact_type="external_draft",
            question=None,
            answer_text="Install with Python 3.10+.",
            claim_text="Requires Python 3.10 or higher.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Requires Python 3.10 or higher."])[0],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_v2 = _add_section(
            session,
            src,
            v2,
            "docs/sdk.md#python",
            "Python Support",
            "Requires Python 3.12 or higher.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.commit()

        llm = FakeLLMClient([])
        verifier = MockNLIVerifier(
            default_scores=NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
        )
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)

        assert summary.candidates_checked == 1
        assert summary.stale_drafts == 1
        assert summary.auto_repaired == 0
        assert summary.needs_review == 0
        assert summary.llm_calls == 0
        assert len(llm.calls) == 0

        session.refresh(draft)
        assert draft.status == AnswerStatus.STALE.value
        ev = session.scalars(
            select(InvalidationEvent).where(InvalidationEvent.answer_id == draft.id)
        ).one()
        assert ev.old_status == AnswerStatus.VERIFIED.value
        assert ev.new_status == AnswerStatus.STALE.value


def test_noise_moved_and_historical_evolution_protection() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_noise_v1 = _add_section(
            session, src, v1, "docs/n.md#s", "N", "Hello world.", embedder, is_current=False
        )
        sec_moved_v1 = _add_section(
            session, src, v1, "docs/m.md#s", "M", "Moved text.", embedder, is_current=False
        )
        sec_hist_v1 = _add_section(
            session, src, v1, "docs/h.md#s", "H", "v1 rate is 10.", embedder, is_current=False
        )
        sec_err_v1 = _add_section(
            session, src, v1, "docs/e.md#s", "E", "v1 typo rate is 10.", embedder, is_current=False
        )

        ans_noise, _ = _add_verified_answer(
            session,
            answer_text="Hello world.",
            claim_text="Hello world.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_noise_v1],
            embedding=embedder.embed_texts(["Hello world."])[0],
        )
        ans_moved, _ = _add_verified_answer(
            session,
            answer_text="Moved text.",
            claim_text="Moved text.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_moved_v1],
            embedding=embedder.embed_texts(["Moved text."])[0],
        )
        ans_hist, _ = _add_verified_answer(
            session,
            answer_text="In v1, rate was 10.",
            claim_text="In v1, rate was 10.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_hist_v1],
            embedding=embedder.embed_texts(["v1 rate is 10."])[0],
            temporal_intent="historical",
        )
        ans_as_of, _ = _add_verified_answer(
            session,
            answer_text="As of v1, rate was 10.",
            claim_text="As of v1, rate was 10.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_hist_v1],
            embedding=embedder.embed_texts(["v1 rate is 10."])[0],
            temporal_intent="as_of_version",
            as_of_version_id="v1",
        )
        ans_err, _ = _add_verified_answer(
            session,
            artifact_type="external_draft",
            question=None,
            answer_text="In v1, rate was 10.",
            claim_text="In v1, rate was 10.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_err_v1],
            embedding=embedder.embed_texts(["v1 typo rate is 10."])[0],
            temporal_intent="historical",
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_noise_v2 = _add_section(
            session, src, v2, "docs/n.md#s", "N", "Hello  world.", embedder, is_current=True
        )
        sec_moved_v2 = _add_section(
            session, src, v2, "docs/m2.md#s", "M", "Moved text.", embedder, is_current=True
        )
        sec_hist_v2 = _add_section(
            session, src, v2, "docs/h.md#s", "H", "v2 rate is 20.", embedder, is_current=True
        )
        sec_err_v2 = _add_section(
            session,
            src,
            v2,
            "docs/e.md#s",
            "E",
            "Correction: v1 rate was 5.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v1, v2, "noise", [sec_noise_v1.id], [sec_noise_v2.id])
        _add_diff(session, src, v1, v2, "moved", [sec_moved_v1.id], [sec_moved_v2.id])
        _add_diff(
            session,
            src,
            v1,
            v2,
            "modified",
            [sec_hist_v1.id],
            [sec_hist_v2.id],
            change_classification="evolution",
        )
        _add_diff(
            session,
            src,
            v1,
            v2,
            "modified",
            [sec_err_v1.id],
            [sec_err_v2.id],
            change_classification="correction",
        )
        session.commit()

        verifier = MockNLIVerifier(
            default_scores=NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
        )
        summary = run_impact_for_snapshot(session, v2.id, FakeLLMClient([]), embedder, verifier)

        assert summary.candidates_checked == 1
        assert summary.stale_drafts == 1
        assert summary.llm_calls == 0

        for untouched in (ans_noise, ans_moved, ans_hist, ans_as_of):
            session.refresh(untouched)
            assert untouched.status == AnswerStatus.VERIFIED.value
        session.refresh(ans_err)
        assert ans_err.status == AnswerStatus.STALE.value


def test_resumable_impact_job_from_running_failed_and_idempotent_completed() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session, src, v1, "docs/cfg.md#k", "Cfg", "Flag is on.", embedder, is_current=False
        )
        ans_done, _ = _add_verified_answer(
            session,
            artifact_type="external_draft",
            question=None,
            answer_text="Flag is on (1).",
            claim_text="Flag is on.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Flag is on."])[0],
        )
        ans_pending, _ = _add_verified_answer(
            session,
            artifact_type="external_draft",
            question=None,
            answer_text="Flag is on (2).",
            claim_text="Flag is on.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Flag is on."])[0],
        )

        # Simulate snapshot stuck in 'running' after processing ans_done.
        v2 = _create_snapshot(
            session, src, "v2", parent_snapshot_id=v1.id, impact_status="running"
        )
        sec_v2 = _add_section(
            session, src, v2, "docs/cfg.md#k", "Cfg", "Flag is off.", embedder, is_current=True
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.add(
            InvalidationEvent(
                snapshot_id=v2.id,
                answer_id=ans_done.id,
                trigger_type="citation_lineage",
                reason="already processed before crash",
                old_status=AnswerStatus.VERIFIED.value,
                new_status=AnswerStatus.STALE.value,
                nli_calls_used=1,
                llm_calls_used=0,
            )
        )
        session.commit()

        # First resume attempt hits an unexpected crash in verifier -> marks snapshot failed.
        def crashing_scorer(premise: str, hypothesis: str) -> NLIScores:
            raise RuntimeError("nli worker crashed")

        with pytest.raises(RuntimeError, match="nli worker crashed"):
            run_impact_for_snapshot(
                session, v2.id, FakeLLMClient([]), embedder, MockNLIVerifier(crashing_scorer)
            )

        session.refresh(v2)
        assert v2.impact_status == "failed"
        failed_run = session.scalars(
            select(SyncRun).where(SyncRun.snapshot_id == v2.id, SyncRun.status == "failed")
        ).one()
        assert failed_run.stage == "impact"
        assert "nli worker crashed" in (failed_run.error_message or "")

        # Second resume attempt succeeds from 'failed' -> skips ans_done, completes ans_pending.
        verifier_ok = MockNLIVerifier(
            default_scores=NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
        )
        summary = run_impact_for_snapshot(session, v2.id, FakeLLMClient([]), embedder, verifier_ok)

        assert summary.candidates_checked == 1
        assert summary.stale_drafts == 1
        session.refresh(v2)
        session.refresh(ans_done)
        session.refresh(ans_pending)
        assert v2.impact_status == "completed"
        assert ans_done.status == AnswerStatus.VERIFIED.value  # Skipped via prior InvalidationEvent
        assert ans_pending.status == AnswerStatus.STALE.value
        assert _count_rows(session, InvalidationEvent) == 2

        completed_run = session.scalars(
            select(SyncRun).where(SyncRun.snapshot_id == v2.id, SyncRun.status == "completed")
        ).one()
        assert completed_run.stage == "impact"
        assert completed_run.candidates_found == 1

        # Re-running on a completed snapshot is an idempotent no-op.
        noop = run_impact_for_snapshot(session, v2.id, FakeLLMClient([]), embedder, verifier_ok)
        assert noop == ImpactRunSummary(
            snapshot_id=v2.id,
            candidates_checked=0,
            skipped_valid=0,
            auto_repaired=0,
            needs_review=0,
            stale_drafts=0,
            nli_calls=0,
            llm_calls=0,
        )
        assert _count_rows(session, SyncRun) == 2


def test_pg_path2_query_compiles_with_cosine_distance_and_overlap() -> None:
    src_id = uuid.uuid4()
    snap_id = uuid.uuid4()
    sec = Section(
        id=uuid.uuid4(),
        snapshot_id=snap_id,
        source_id=src_id,
        section_key="docs/migration.md#v2",
        title="Migration",
        content="@validator is deprecated",
        content_hash="a" * 64,
        embedding=_basis_vec(0),
        entities=["@validator"],
        valid_from=datetime.now(UTC),
        is_current=True,
    )
    eligible = _eligible_answer_ids_subquery(src_id, snap_id)
    stmt = _build_pg_path2_query(eligible, sec, 0.75)
    assert stmt is not None
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in sql
    assert "&&" in sql


def test_resume_skips_answer_auto_repaired_by_same_snapshot() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/api.md#limit",
            "Limit",
            "Limit is 10.",
            embedder,
            is_current=False,
        )
        ans_first, _ = _add_verified_answer(
            session,
            question="What is the API limit?",
            answer_text="Limit is 10.",
            claim_text="Limit is 10.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Limit is 10."])[0],
        )
        ans_second, _ = _add_verified_answer(
            session,
            question="What is the second limit note?",
            answer_text="Limit applies to the second tier.",
            claim_text="Limit applies to the second tier.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Limit applies to the second tier."])[0],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id, impact_status="pending")
        sec_v2 = _add_section(
            session,
            src,
            v2,
            "docs/api.md#limit",
            "Limit",
            "Limit is 20.",
            embedder,
            is_current=True,
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.commit()

        llm_first = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="Limit is 20.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Limit is 20.",
                            claim_type="verifiable_fact",
                            entities=[],
                        )
                    ],
                )
            ]
        )

        def crash_on_second(premise: str, hypothesis: str) -> NLIScores:
            if "second" in hypothesis:
                raise RuntimeError("transient nli failure")
            if "Limit is 20." in premise and "Limit is 20." in hypothesis:
                return NLIScores(entailment=0.95, neutral=0.03, contradiction=0.02)
            return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)

        with pytest.raises(RuntimeError, match="transient nli failure"):
            run_impact_for_snapshot(
                session, v2.id, llm_first, embedder, MockNLIVerifier(crash_on_second)
            )

        session.refresh(v2)
        session.refresh(ans_first)
        assert v2.impact_status == "failed"
        assert ans_first.status == AnswerStatus.SUPERSEDED.value
        repaired_first = session.scalars(
            select(Answer).where(Answer.parent_answer_id == ans_first.id)
        ).one()
        assert repaired_first.suppressed_snapshot_id == v2.id

        # Also clear suppressed_snapshot_id to confirm the parent_answer_id guard itself works.
        repaired_first.suppressed_snapshot_id = None
        session.commit()

        llm_resume = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="Limit is 20 (updated).",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Limit is 20.",
                            claim_type="verifiable_fact",
                            entities=[],
                        )
                    ],
                )
            ]
        )

        def scorer_resume(premise: str, hypothesis: str) -> NLIScores:
            if "Limit is 20." in premise and "Limit is 20." in hypothesis:
                return NLIScores(entailment=0.95, neutral=0.03, contradiction=0.02)
            return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)

        summary = run_impact_for_snapshot(
            session, v2.id, llm_resume, embedder, MockNLIVerifier(scorer_resume)
        )
        assert summary.candidates_checked == 1
        assert summary.auto_repaired == 1
        session.refresh(v2)
        session.refresh(repaired_first)
        session.refresh(ans_second)
        assert v2.impact_status == "completed"
        assert repaired_first.status == AnswerStatus.VERIFIED.value
        assert ans_second.status == AnswerStatus.SUPERSEDED.value
        assert (
            session.scalars(
                select(Answer).where(Answer.parent_answer_id == repaired_first.id)
            ).first()
            is None
        )


def test_path2_contradiction_not_masked_by_missing_code_symbol() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/retry.md#cli",
            "Retry CLI",
            "Use @retry with --max-attempts to enable retries.",
            embedder,
            is_current=False,
            embedding=_basis_vec(4),
            entities=["@retry", "--max-attempts"],
        )
        draft, _ = _add_verified_answer(
            session,
            artifact_type="external_draft",
            question=None,
            answer_text="Use @retry with --max-attempts.",
            claim_text="Use @retry with --max-attempts to enable retries.",
            claim_type="code_assertion",
            evidence_sections=[sec_v1],
            embedding=_basis_vec(4),
            entities=["@retry", "--max-attempts"],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        _add_section(
            session,
            src,
            v2,
            "docs/retry.md#cli",
            "Retry CLI",
            "Use @retry with --max-attempts to enable retries.",
            embedder,
            is_current=True,
            embedding=_basis_vec(4),
            entities=["@retry", "--max-attempts"],
        )
        # Added section omits --max-attempts and contradicts @retry without lifecycle cues.
        added = _add_section(
            session,
            src,
            v2,
            "docs/retry.md#policy",
            "Retry Policy",
            "Automatic @retry is forbidden in production services.",
            embedder,
            is_current=True,
            embedding=_basis_vec(4),
            entities=["@retry"],
        )
        _add_diff(session, src, v1, v2, "added", [], [added.id])
        session.commit()

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "forbidden in production" in premise:
                return NLIScores(entailment=0.04, neutral=0.08, contradiction=0.88)
            return NLIScores(entailment=0.92, neutral=0.06, contradiction=0.02)

        summary = run_impact_for_snapshot(
            session, v2.id, FakeLLMClient([]), embedder, MockNLIVerifier(scorer)
        )
        assert summary.candidates_checked == 1
        assert summary.stale_drafts == 1
        assert summary.skipped_valid == 0
        assert summary.nli_calls >= 1
        session.refresh(draft)
        assert draft.status == AnswerStatus.STALE.value


def test_split_diff_multi_symbol_code_assertion_stays_valid() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/retry.md#all",
            "Retries",
            "Use @retry with --max-attempts to configure retries.",
            embedder,
            is_current=False,
            embedding=_basis_vec(6),
            entities=["@retry", "--max-attempts"],
        )
        ans, _ = _add_verified_answer(
            session,
            question="How do I configure retries?",
            answer_text="Use @retry with --max-attempts.",
            claim_text="Use @retry with --max-attempts to configure retries.",
            claim_type="code_assertion",
            evidence_sections=[sec_v1],
            embedding=_basis_vec(6),
            entities=["@retry", "--max-attempts"],
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        part_one = _add_section(
            session,
            src,
            v2,
            "docs/retry.md#decorator",
            "Retry Decorator",
            "Use @retry to enable retry handling.",
            embedder,
            is_current=True,
            embedding=_basis_vec(6),
            entities=["@retry"],
        )
        part_two = _add_section(
            session,
            src,
            v2,
            "docs/retry.md#flag",
            "Retry Flag",
            "Pass --max-attempts to configure retry count.",
            embedder,
            is_current=True,
            embedding=_basis_vec(6),
            entities=["--max-attempts"],
        )
        _add_diff(session, src, v1, v2, "split", [sec_v1.id], [part_one.id, part_two.id])
        session.commit()

        verifier = MockNLIVerifier(
            default_scores=NLIScores(entailment=0.90, neutral=0.08, contradiction=0.02)
        )
        llm = FakeLLMClient([])
        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, verifier)
        assert summary.candidates_checked == 1
        assert summary.skipped_valid == 1
        assert summary.auto_repaired == 0
        assert summary.needs_review == 0
        assert summary.llm_calls == 0
        session.refresh(ans)
        assert ans.status == AnswerStatus.VERIFIED.value


def test_approve_candidate_without_verifiable_claims_keeps_extra_sections() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_v1 = _add_section(
            session, src, v1, "docs/note.md#a", "Note", "Updated note.", embedder, is_current=True
        )
        ans = Answer(
            artifact_type="qa",
            question="Any note?",
            temporal_intent="current_state",
            answer_text="Original.",
            status=AnswerStatus.NEEDS_REVIEW.value,
        )
        session.add(ans)
        session.flush()
        session.add(
            Claim(
                answer_id=ans.id,
                claim_index=0,
                claim_type="non_verifiable",
                claim_text="Caveat only.",
                embedding=None,
                entities=[],
                verification_status="non_verifiable",
                nli_score=None,
                verifier_model="mock-nli",
                thresholds_version="v1:s=0.75,c=0.70,u=0.45",
            )
        )
        session.add(
            CandidateRepair(
                answer_id=ans.id,
                snapshot_id=v1.id,
                candidate_text="Human approved note.",
                failure_reason="all non-verifiable",
                conflicting_section_ids=[sec_v1.id],
            )
        )
        session.commit()

        promoted = approve_candidate(session, ans.id)
        edges = list(
            session.scalars(
                select(ClaimEvidence)
                .join(Claim, Claim.id == ClaimEvidence.claim_id)
                .where(Claim.answer_id == promoted.id)
            )
        )
        assert len(edges) == 1
        assert edges[0].section_id == sec_v1.id
        assert edges[0].relation == "human_override"
        assert edges[0].nli_label == "human_override"


def test_as_of_version_correction_repair_excludes_v1_and_preserves_intent() -> None:
    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)
    with Session(engine) as session:
        src = _create_source(session)
        v1 = _create_snapshot(session, src, "v1", impact_status="completed")
        sec_a_v1 = _add_section(
            session,
            src,
            v1,
            "docs/rates.md#default",
            "Rates",
            "Default v1 rate is 10 per second.",
            embedder,
            is_current=False,
        )
        sec_b_v1 = _add_section(
            session,
            src,
            v1,
            "docs/rates.md#burst",
            "Burst",
            "Burst v1 cap is 50 requests.",
            embedder,
            is_current=False,
        )
        old_ans, _ = _add_verified_answer(
            session,
            question="What is the default v1 rate?",
            answer_text="As of v1, default rate was 10 per second.",
            claim_text="Default v1 rate is 10 per second.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_a_v1],
            embedding=embedder.embed_texts(["Default v1 rate is 10 per second."])[0],
            temporal_intent="as_of_version",
            as_of_version_id="v1",
        )

        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_a_v2 = _add_section(
            session,
            src,
            v2,
            "docs/rates.md#default",
            "Rates",
            "Correction: default v1 rate was 5 per second.",
            embedder,
            is_current=True,
        )
        _add_diff(
            session,
            src,
            v1,
            v2,
            "modified",
            [sec_a_v1.id],
            [sec_a_v2.id],
            change_classification="correction",
        )
        session.commit()

        # LLM attempts to return current_state + as_of_version_id=None; engine must preserve both.
        llm = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="Correction: default v1 rate was 5 per second.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Default v1 rate was 5 per second.",
                            claim_type="verifiable_fact",
                            entities=[],
                        )
                    ],
                )
            ]
        )

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "was 5 per second" in premise and "was 5 per second" in hypothesis:
                return NLIScores(entailment=0.95, neutral=0.03, contradiction=0.02)
            if "Burst v1 cap" in premise:
                return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)
            return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)

        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, MockNLIVerifier(scorer))
        assert summary.auto_repaired == 1

        # Repair prompt must contain corrected v2 section and exclude uncorrected v1 section.
        repair_user = llm.calls[0][1]
        assert "Correction: default v1 rate was 5 per second." in repair_user
        assert "Default v1 rate is 10 per second." not in repair_user
        # Unrelated historical v1 context remains available.
        assert sec_b_v1.content in repair_user

        new_ans = session.scalars(
            select(Answer).where(Answer.parent_answer_id == old_ans.id)
        ).one()
        assert new_ans.status == AnswerStatus.VERIFIED.value
        assert new_ans.temporal_intent == "as_of_version"
        assert new_ans.as_of_version_id == "v1"
        assert new_ans.suppressed_snapshot_id == v2.id
        ev_rows = list(
            session.scalars(
                select(ClaimEvidence)
                .join(Claim, Claim.id == ClaimEvidence.claim_id)
                .where(Claim.answer_id == new_ans.id)
            )
        )
        assert len(ev_rows) == 1
        assert ev_rows[0].section_id == sec_a_v2.id


def test_repair_retrieval_non_db_error_isolates_answer_and_sqlalchemy_error_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import OperationalError

    import truthgraph.impact.engine as engine_module

    engine = _make_sqlite_engine()
    embedder = HashFakeEmbeddingProvider(dim=EMBEDDING_DIM)

    with Session(engine) as session:
        src = _create_source(session, "acme/isolation")
        v1 = _create_snapshot(session, src, "v1")
        sec1_v1 = _add_section(
            session,
            src,
            v1,
            "docs/a.md#one",
            "One",
            "Feature one uses alpha=1.",
            embedder,
            is_current=False,
        )
        sec2_v1 = _add_section(
            session,
            src,
            v1,
            "docs/b.md#two",
            "Two",
            "Feature two uses beta=2.",
            embedder,
            is_current=False,
        )
        ans1, _ = _add_verified_answer(
            session,
            question="What does feature one use?",
            answer_text="Feature one uses alpha=1.",
            claim_text="Feature one uses alpha=1.",
            claim_type="verifiable_fact",
            evidence_sections=[sec1_v1],
            embedding=embedder.embed_texts(["Feature one uses alpha=1."])[0],
        )
        ans2, _ = _add_verified_answer(
            session,
            question="What does feature two use?",
            answer_text="Feature two uses beta=2.",
            claim_text="Feature two uses beta=2.",
            claim_type="verifiable_fact",
            evidence_sections=[sec2_v1],
            embedding=embedder.embed_texts(["Feature two uses beta=2."])[0],
        )
        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec1_v2 = _add_section(
            session, src, v2, "docs/a.md#one", "One", "Feature one uses alpha=9.", embedder
        )
        sec2_v2 = _add_section(
            session, src, v2, "docs/b.md#two", "Two", "Feature two uses beta=8.", embedder
        )
        _add_diff(session, src, v1, v2, "modified", [sec1_v1.id], [sec1_v2.id])
        _add_diff(session, src, v1, v2, "modified", [sec2_v1.id], [sec2_v2.id])
        session.commit()

        orig_retrieve = engine_module.retrieve_sections

        def _flaky_retrieve(sess: Session, query: str, *args: Any, **kwargs: Any) -> Any:
            if "feature one" in query:
                raise RuntimeError("embedder failure for ans1")
            return orig_retrieve(sess, query, *args, **kwargs)

        monkeypatch.setattr(engine_module, "retrieve_sections", _flaky_retrieve)

        def scorer(premise: str, hypothesis: str) -> NLIScores:
            if "beta=" in hypothesis and "alpha=" in premise:
                return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)
            if "alpha=" in hypothesis and "beta=" in premise:
                return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)
            if "beta=8" in premise and "beta=8" in hypothesis:
                return NLIScores(entailment=0.95, neutral=0.03, contradiction=0.02)
            return NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)

        llm = FakeLLMClient(
            [
                DraftAnswerPayload(
                    answer_text="Feature two uses beta=8.",
                    temporal_intent="current_state",
                    as_of_version_id=None,
                    claims=[
                        DecomposedClaim(
                            claim_text="Feature two uses beta=8.",
                            claim_type="verifiable_fact",
                            entities=[],
                        )
                    ],
                )
            ]
        )

        summary = run_impact_for_snapshot(session, v2.id, llm, embedder, MockNLIVerifier(scorer))
        assert summary.needs_review == 1
        assert summary.auto_repaired == 1
        session.refresh(v2)
        assert v2.impact_status == "completed"

        session.refresh(ans1)
        session.refresh(ans2)
        assert ans1.status == AnswerStatus.NEEDS_REVIEW.value
        assert ans2.status == AnswerStatus.SUPERSEDED.value
        repairs = list(
            session.scalars(select(CandidateRepair).where(CandidateRepair.answer_id == ans1.id))
        )
        assert len(repairs) == 1
        assert "Repair retrieval failed (RuntimeError)" in repairs[0].failure_reason

    # Verify SQLAlchemyError is NOT swallowed during Stage-2 repair retrieval.
    with Session(engine) as session:
        src = _create_source(session, "acme/db-fail")
        v1 = _create_snapshot(session, src, "v1")
        sec_v1 = _add_section(
            session,
            src,
            v1,
            "docs/c.md#three",
            "Three",
            "Feature three uses gamma=1.",
            embedder,
            is_current=False,
        )
        _add_verified_answer(
            session,
            question="What does feature three use?",
            answer_text="Feature three uses gamma=1.",
            claim_text="Feature three uses gamma=1.",
            claim_type="verifiable_fact",
            evidence_sections=[sec_v1],
            embedding=embedder.embed_texts(["Feature three uses gamma=1."])[0],
        )
        v2 = _create_snapshot(session, src, "v2", parent_snapshot_id=v1.id)
        sec_v2 = _add_section(
            session, src, v2, "docs/c.md#three", "Three", "Feature three uses gamma=2.", embedder
        )
        _add_diff(session, src, v1, v2, "modified", [sec_v1.id], [sec_v2.id])
        session.commit()

        def _db_err(*_args: Any, **_kwargs: Any) -> Any:
            raise OperationalError("SELECT 1", {}, Exception("connection lost"))

        monkeypatch.setattr(engine_module, "retrieve_sections", _db_err)
        with pytest.raises(OperationalError):
            run_impact_for_snapshot(
                session,
                v2.id,
                FakeLLMClient([]),
                embedder,
                MockNLIVerifier(
                    default_scores=NLIScores(entailment=0.05, neutral=0.10, contradiction=0.85)
                ),
            )
        session.refresh(v2)
        assert v2.impact_status == "failed"

